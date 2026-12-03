#!/usr/bin/env python3
"""
src/09_engineer_lai_27_features.py

Replicates the complete 27-indicator patent value feature set from Lai, Wei, & Hwang (2026)
("Identification of Valuable Patents: New Indicators and Effects of Prediction Time Points",
Research Policy 55, 105512) and its Online Appendix across our labeled Fortune 500
Stage 3 evaluation cohort (2011-2013, N=40,381), without modifying any Lin (2015) files.

All 27 features follow Section 3.1 (Tables 3-6) and Online Appendix Section A1:
  A. 14 Baseline Indicators (10 Static, 4 Dynamic):
     patent_scope, patent_claims, family_size_countries*, family_size_us*,
     forward_citations*, backward_citations, non_patent_citations, originality_cpc,
     generality_cpc*, technology_cycle_time, inventor_team_size, small_entity,
     patent_examination_duration, claim_length
  B. 4 Examination-Based Indicators from PatEx + event_codes (2 Static, 2 Dynamic):
     appeals, log_count*, log_duration* (days), final_rejections
  C. 3 Patent-Citation-Network Indicators over full USPTO DAG (3 Dynamic):
     cd*, mcd*, spnp* [ln(SPNP + 1)]
  D. 6 Claim-Text Indicators from full claim texts & USPTO Eligibility Guidance (6 Static):
     abstractness_economic, abstractness_human, abstractness_idea, abstractness_math,
     readability_clindex, readability_smog
  (* indicates dynamic indicator governed by `--cutoff-years`, default 11.5 years)

Outputs:
  - data/processed/lai_2026_27_features.parquet (patent_id, grant_year, Y3, + 27 features)
  - data/processed/lai_2026_27_descriptive_stats.csv (Mean, S.D., Min, Max, Missing %)
"""

import argparse
import collections
import csv
import logging
import math
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


BASELINE_14_COLS: List[str] = [
    "patent_scope",
    "patent_claims",
    "family_size_countries",
    "family_size_us",
    "forward_citations",
    "backward_citations",
    "non_patent_citations",
    "originality_cpc",
    "generality_cpc",
    "technology_cycle_time",
    "inventor_team_size",
    "small_entity",
    "patent_examination_duration",
    "claim_length",
]

EXAMINATION_4_COLS: List[str] = [
    "appeals",
    "log_count",
    "log_duration",
    "final_rejections",
]

NETWORK_3_COLS: List[str] = [
    "cd",
    "mcd",
    "spnp",
]

TEXT_6_COLS: List[str] = [
    "abstractness_economic",
    "abstractness_human",
    "abstractness_idea",
    "abstractness_math",
    "readability_clindex",
    "readability_smog",
]

ALL_27_FEATURES: List[str] = BASELINE_14_COLS + EXAMINATION_4_COLS + NETWORK_3_COLS + TEXT_6_COLS

FEATURE_META: Dict[str, Tuple[str, str]] = {
    "patent_scope": ("Baseline", "Static"),
    "patent_claims": ("Baseline", "Static"),
    "family_size_countries": ("Baseline", "Dynamic"),
    "family_size_us": ("Baseline", "Dynamic"),
    "forward_citations": ("Baseline", "Dynamic"),
    "backward_citations": ("Baseline", "Static"),
    "non_patent_citations": ("Baseline", "Static"),
    "originality_cpc": ("Baseline", "Static"),
    "generality_cpc": ("Baseline", "Dynamic"),
    "technology_cycle_time": ("Baseline", "Static"),
    "inventor_team_size": ("Baseline", "Static"),
    "small_entity": ("Baseline", "Static"),
    "patent_examination_duration": ("Baseline", "Static"),
    "claim_length": ("Baseline", "Static"),
    "appeals": ("Examination", "Static"),
    "log_count": ("Examination", "Dynamic"),
    "log_duration": ("Examination", "Dynamic"),
    "final_rejections": ("Examination", "Static"),
    "cd": ("Citation-Network", "Dynamic"),
    "mcd": ("Citation-Network", "Dynamic"),
    "spnp": ("Citation-Network", "Dynamic"),
    "abstractness_economic": ("Claim-Text", "Static"),
    "abstractness_human": ("Claim-Text", "Static"),
    "abstractness_idea": ("Claim-Text", "Static"),
    "abstractness_math": ("Claim-Text", "Static"),
    "readability_clindex": ("Claim-Text", "Static"),
    "readability_smog": ("Claim-Text", "Static"),
}


def setup_logger() -> logging.Logger:
    """Configures structured line-buffered console logging."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    logger = logging.getLogger("09_engineer_lai_27_features")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


def compile_cpp_helper(cpp_source: str, bin_path: Path) -> Path:
    """Compiles an embedded C++ source snippet with g++ -O3 into bin_path."""
    src_path = bin_path.with_suffix(".cpp")
    src_path.write_text(cpp_source, encoding="utf-8")
    subprocess.run(["g++", "-O3", str(src_path), "-o", str(bin_path)], check=True)
    return bin_path


# -----------------------------------------------------------------------------
# C++ Engine 1: Full USPTO Citation Network (cd, mcd, spnp, fwd_cites_net)
# -----------------------------------------------------------------------------
CITE_NET_27_CPP = r"""
#include <bits/stdc++.h>
using namespace std;

static inline uint32_t parse_ymd(const char* s, size_t len) {
    if (len < 10) return 0;
    uint32_t y = (s[0]-'0')*1000 + (s[1]-'0')*100 + (s[2]-'0')*10 + (s[3]-'0');
    uint32_t m = (s[5]-'0')*10 + (s[6]-'0');
    uint32_t d = (s[8]-'0')*10 + (s[9]-'0');
    return y*10000 + m*100 + d;
}

static inline uint64_t fnv1a(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct NodeRaw {
    uint32_t off;
    uint32_t len;
    uint32_t ymd;
};

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    if (argc < 6) return 1;
    string g_patent_zip = argv[1];
    string g_cite_zip   = argv[2];
    string cohort_file  = argv[3];
    string bwd_ext_file = argv[4];
    string out_file     = argv[5];

    struct CohInfo {
        string pid;
        uint32_t g_ymd;
        uint32_t c_ymd;
        uint32_t node_idx = UINT32_MAX;
    };
    vector<CohInfo> cohorts;
    {
        ifstream fin(cohort_file);
        string line;
        while (getline(fin, line)) {
            if (line.empty()) continue;
            stringstream ss(line);
            string pid; uint32_t gy, cy;
            ss >> pid >> gy >> cy;
            cohorts.push_back({pid, gy, cy, UINT32_MAX});
        }
    }

    unordered_map<string, uint32_t> pre_ref_map;
    pre_ref_map.reserve(500000);

    // 1. Stream g_patent.tsv.zip
    string id_pool;
    id_pool.reserve(90000000);
    vector<NodeRaw> nodes;
    nodes.reserve(10000000);
    {
        string cmd = "unzip -p \"" + g_patent_zip + "\"";
        FILE* fp = popen(cmd.c_str(), "r");
        if (!fp) return 2;
        setvbuf(fp, nullptr, _IOFBF, 1 << 22);
        char* line = nullptr;
        size_t cap = 0;
        ssize_t nread;
        if ((nread = getline(&line, &cap, fp)) <= 0) return 3;
        while ((nread = getline(&line, &cap, fp)) > 0) {
            char* p0 = line;
            char* t1 = (char*)memchr(p0, '\t', nread); if (!t1) continue;
            char* t2 = (char*)memchr(t1 + 1, '\t', (line + nread) - (t1 + 1)); if (!t2) continue;
            char* t3 = (char*)memchr(t2 + 1, '\t', (line + nread) - (t2 + 1));
            if (!t3) t3 = line + nread;

            size_t id_len = t1 - p0;
            if (id_len >= 2 && p0[0] == '"' && p0[id_len-1] == '"') { p0++; id_len -= 2; }
            char* d0 = t2 + 1;
            size_t d_len = t3 - d0;
            if (d_len >= 2 && d0[0] == '"' && d0[d_len-1] == '"') { d0++; d_len -= 2; }
            uint32_t ymd = parse_ymd(d0, d_len);
            if (ymd == 0 || id_len == 0) continue;

            uint32_t off = id_pool.size();
            id_pool.append(p0, id_len);
            nodes.push_back({off, (uint32_t)id_len, ymd});
        }
        free(line);
        pclose(fp);
    }
    uint32_t N = nodes.size();

    // Sort nodes chronologically by (ymd, id) so 0..N-1 is strictly topological
    vector<uint32_t> sort_order(N);
    iota(sort_order.begin(), sort_order.end(), 0);
    sort(sort_order.begin(), sort_order.end(), [&](uint32_t a, uint32_t b) {
        if (nodes[a].ymd != nodes[b].ymd) return nodes[a].ymd < nodes[b].ymd;
        size_t la = nodes[a].len, lb = nodes[b].len;
        int cmp = memcmp(id_pool.data() + nodes[a].off, id_pool.data() + nodes[b].off, min(la, lb));
        if (cmp != 0) return cmp < 0;
        return la < lb;
    });
    vector<NodeRaw> sorted_nodes(N);
    vector<uint32_t> dates(N);
    for (uint32_t i = 0; i < N; ++i) {
        sorted_nodes[i] = nodes[sort_order[i]];
        dates[i] = sorted_nodes[i].ymd;
    }
    vector<NodeRaw>().swap(nodes);
    vector<uint32_t>().swap(sort_order);

    const uint32_t HT_SIZE = 1u << 24;
    const uint32_t HT_MASK = HT_SIZE - 1;
    vector<uint32_t> ht(HT_SIZE, UINT32_MAX);
    for (uint32_t i = 0; i < N; ++i) {
        const char* s = id_pool.data() + sorted_nodes[i].off;
        uint32_t len = sorted_nodes[i].len;
        uint32_t h = (uint32_t)(fnv1a(s, len) & HT_MASK);
        while (ht[h] != UINT32_MAX) h = (h + 1) & HT_MASK;
        ht[h] = i;
    }
    auto lookup = [&](const char* s, size_t len) -> uint32_t {
        uint32_t h = (uint32_t)(fnv1a(s, len) & HT_MASK);
        while (ht[h] != UINT32_MAX) {
            uint32_t idx = ht[h];
            if (sorted_nodes[idx].len == len && memcmp(id_pool.data() + sorted_nodes[idx].off, s, len) == 0)
                return idx;
            h = (h + 1) & HT_MASK;
        }
        return UINT32_MAX;
    };

    for (uint32_t c = 0; c < cohorts.size(); ++c) {
        cohorts[c].node_idx = lookup(cohorts[c].pid.data(), cohorts[c].pid.size());
    }
    vector<uint32_t> node_to_coh(N, UINT32_MAX);
    for (uint32_t c = 0; c < cohorts.size(); ++c) {
        if (cohorts[c].node_idx != UINT32_MAX) node_to_coh[cohorts[c].node_idx] = c;
    }

    // Track pre-1976 refs cited by cohort patents for exact CD/mCD computation
    vector<vector<uint32_t>> pre_ref_fwd;
    {
        ifstream fin(bwd_ext_file);
        string line;
        while (getline(fin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line.empty()) continue;
            if (lookup(line.data(), line.size()) == UINT32_MAX) {
                if (pre_ref_map.find(line) == pre_ref_map.end()) {
                    uint32_t id = pre_ref_fwd.size();
                    pre_ref_map[line] = id;
                    pre_ref_fwd.emplace_back();
                }
            }
        }
    }

    // 2. Stream g_us_patent_citation.tsv.zip -> temporary edge binary
    string edge_tmp = out_file + ".edges.bin";
    vector<uint32_t> deg(N, 0);
    vector<uint32_t> pre1976_in(N, 0);
    vector<vector<int64_t>> coh_bwd(cohorts.size());
    long long dag_edges = 0;
    {
        FILE* fout_bin = fopen(edge_tmp.c_str(), "wb");
        setvbuf(fout_bin, nullptr, _IOFBF, 1 << 22);
        string cmd = "unzip -p \"" + g_cite_zip + "\"";
        FILE* fp = popen(cmd.c_str(), "r");
        if (!fp) return 4;
        setvbuf(fp, nullptr, _IOFBF, 1 << 22);
        char* line = nullptr;
        size_t cap = 0;
        ssize_t nread;
        if ((nread = getline(&line, &cap, fp)) <= 0) return 5;
        struct Pair { uint32_t u, v; };
        vector<Pair> wbuf;
        wbuf.reserve(1 << 16);

        while ((nread = getline(&line, &cap, fp)) > 0) {
            char* p0 = line;
            char* t1 = (char*)memchr(p0, '\t', nread); if (!t1) continue;
            char* t2 = (char*)memchr(t1 + 1, '\t', (line + nread) - (t1 + 1)); if (!t2) continue;
            char* p2 = t2 + 1;
            char* t3 = (char*)memchr(p2, '\t', (line + nread) - p2);
            if (!t3) t3 = line + nread;

            size_t len_citing = t1 - p0;
            if (len_citing >= 2 && p0[0] == '"' && p0[len_citing-1] == '"') { p0++; len_citing -= 2; }
            size_t len_cited = t3 - p2;
            if (len_cited >= 2 && p2[0] == '"' && p2[len_cited-1] == '"') { p2++; len_cited -= 2; }

            uint32_t v_citing = lookup(p0, len_citing);
            if (v_citing == UINT32_MAX) continue;
            uint32_t u_cited = lookup(p2, len_cited);
            if (u_cited == UINT32_MAX) {
                pre1976_in[v_citing]++;
                if (!pre_ref_map.empty()) {
                    auto it = pre_ref_map.find(string(p2, len_cited));
                    if (it != pre_ref_map.end()) {
                        uint32_t pid_pre = it->second;
                        pre_ref_fwd[pid_pre].push_back(v_citing);
                        if (node_to_coh[v_citing] != UINT32_MAX) {
                            coh_bwd[node_to_coh[v_citing]].push_back(-1LL - (int64_t)pid_pre);
                        }
                    }
                }
                continue;
            }
            if (u_cited < v_citing) {
                dag_edges++;
                deg[u_cited]++;
                wbuf.push_back({u_cited, v_citing});
                if (wbuf.size() >= (1 << 16)) {
                    fwrite(wbuf.data(), sizeof(Pair), wbuf.size(), fout_bin);
                    wbuf.clear();
                }
                if (node_to_coh[v_citing] != UINT32_MAX) {
                    coh_bwd[node_to_coh[v_citing]].push_back((int64_t)u_cited);
                }
            }
        }
        if (!wbuf.empty()) fwrite(wbuf.data(), sizeof(Pair), wbuf.size(), fout_bin);
        free(line);
        pclose(fp);
        fclose(fout_bin);
    }

    string().swap(id_pool);
    vector<NodeRaw>().swap(sorted_nodes);
    vector<uint32_t>().swap(ht);
    pre_ref_map.clear();

    // 3. Build Deduplicated Forward CSR (u_cited -> v_citing)
    vector<uint64_t> head(N + 1, 0);
    for (uint32_t i = 0; i < N; ++i) head[i + 1] = head[i] + deg[i];
    vector<uint32_t> adj(dag_edges);
    vector<uint64_t> cur = head;
    {
        FILE* fin_bin = fopen(edge_tmp.c_str(), "rb");
        setvbuf(fin_bin, nullptr, _IOFBF, 1 << 22);
        struct Pair { uint32_t u, v; };
        vector<Pair> rbuf(1 << 16);
        size_t got;
        while ((got = fread(rbuf.data(), sizeof(Pair), rbuf.size(), fin_bin)) > 0) {
            for (size_t i = 0; i < got; ++i) adj[cur[rbuf[i].u]++] = rbuf[i].v;
        }
        fclose(fin_bin);
    }
    remove(edge_tmp.c_str());
    vector<uint32_t>().swap(deg);
    vector<uint64_t>().swap(cur);

    vector<uint64_t> new_head(N + 1, 0);
    uint64_t write_pos = 0;
    for (uint32_t u = 0; u < N; ++u) {
        uint64_t s = head[u], e = head[u + 1];
        if (e > s) {
            sort(adj.begin() + s, adj.begin() + e);
            auto it_end = unique(adj.begin() + s, adj.begin() + e);
            uint64_t len = it_end - (adj.begin() + s);
            if (write_pos != s) memmove(&adj[write_pos], &adj[s], len * sizeof(uint32_t));
            write_pos += len;
        }
        new_head[u + 1] = write_pos;
    }
    head.swap(new_head);
    vector<uint64_t>().swap(new_head);
    adj.resize(write_pos);
    adj.shrink_to_fit();

    for (auto& vec : pre_ref_fwd) {
        sort(vec.begin(), vec.end());
        vec.erase(unique(vec.begin(), vec.end()), vec.end());
    }
    for (auto& vec : coh_bwd) {
        sort(vec.begin(), vec.end());
        vec.erase(unique(vec.begin(), vec.end()), vec.end());
    }

    // 4. Forward DP: in_paths[u]
    vector<long double> in_paths(N, 0.0L);
    for (uint32_t u = 0; u < N; ++u) {
        in_paths[u] += 1.0L + (long double)pre1976_in[u];
        long double val = in_paths[u];
        uint64_t s = head[u], e = head[u + 1];
        for (uint64_t k = s; k < e; ++k) in_paths[adj[k]] += val;
    }
    vector<uint32_t>().swap(pre1976_in);

    // 5. Dynamic Backward DP: exact per-cutoff out_paths[c]
    unordered_map<uint32_t, vector<uint32_t>> by_cutoff;
    uint32_t min_coh_idx = N;
    for (uint32_t c = 0; c < cohorts.size(); ++c) {
        if (cohorts[c].node_idx != UINT32_MAX) {
            by_cutoff[cohorts[c].c_ymd].push_back(c);
            min_coh_idx = min(min_coh_idx, cohorts[c].node_idx);
        }
    }
    vector<uint32_t> unique_cutoffs;
    for (auto& kv : by_cutoff) unique_cutoffs.push_back(kv.first);
    sort(unique_cutoffs.begin(), unique_cutoffs.end());

    vector<long double> coh_out_paths(cohorts.size(), 1.0L);
    vector<long double> dp(N - min_coh_idx, 1.0L);
    for (uint32_t cymd : unique_cutoffs) {
        uint32_t cutoff_idx = upper_bound(dates.begin(), dates.end(), cymd) - dates.begin();
        if (cutoff_idx <= min_coh_idx) continue;
        for (uint32_t u = cutoff_idx; u-- > min_coh_idx; ) {
            long double s = 1.0L;
            uint64_t es = head[u], ee = head[u + 1];
            for (uint64_t k = es; k < ee; ++k) {
                uint32_t w = adj[k];
                if (w < cutoff_idx) s += dp[w - min_coh_idx];
                else break;
            }
            dp[u - min_coh_idx] = s;
        }
        for (uint32_t c : by_cutoff[cymd]) {
            coh_out_paths[c] = dp[cohorts[c].node_idx - min_coh_idx];
        }
    }
    vector<long double>().swap(dp);

    // 6. Compute exact spnp = ln(SPNP + 1), cd, mcd = n_A * cd, and fwd_cites_net
    vector<uint32_t> stamp_A(N, 0), stamp_B(N, 0);
    ofstream fout(out_file);
    fout << "patent_id\tspnp\tcd\tmcd\tfwd_cites_net\n";
    fout << setprecision(12);

    for (uint32_t c = 0; c < cohorts.size(); ++c) {
        uint32_t u_p = cohorts[c].node_idx;
        if (u_p == UINT32_MAX) {
            fout << cohorts[c].pid << "\t0.0\t0.0\t0.0\t0\n";
            continue;
        }
        uint32_t g_ymd = cohorts[c].g_ymd;
        uint32_t c_ymd = cohorts[c].c_ymd;
        uint32_t epoch = c + 1;

        uint64_t n_A = 0, n_B = 0, n_AB = 0, fwd_cnt = 0;
        for (uint64_t k = head[u_p]; k < head[u_p + 1]; ++k) {
            uint32_t w = adj[k];
            if (dates[w] > c_ymd) break;
            fwd_cnt++;
            if (dates[w] > g_ymd) {
                if (stamp_A[w] != epoch) { stamp_A[w] = epoch; n_A++; }
            }
        }
        uint32_t min_w_after = upper_bound(dates.begin(), dates.end(), g_ymd) - dates.begin();
        for (int64_t ref : coh_bwd[c]) {
            if (ref >= 0) {
                uint32_t r = (uint32_t)ref;
                auto it_beg = adj.begin() + head[r];
                auto it_end = adj.begin() + head[r + 1];
                auto it = lower_bound(it_beg, it_end, min_w_after);
                for (; it != it_end; ++it) {
                    uint32_t w = *it;
                    if (dates[w] > c_ymd) break;
                    if (w == u_p) continue;
                    if (stamp_B[w] != epoch) {
                        stamp_B[w] = epoch;
                        n_B++;
                        if (stamp_A[w] == epoch) n_AB++;
                    }
                }
            } else {
                uint32_t pre_id = (uint32_t)(-1LL - ref);
                for (uint32_t w : pre_ref_fwd[pre_id]) {
                    if (dates[w] <= g_ymd) continue;
                    if (dates[w] > c_ymd) break;
                    if (w == u_p) continue;
                    if (stamp_B[w] != epoch) {
                        stamp_B[w] = epoch;
                        n_B++;
                        if (stamp_A[w] == epoch) n_AB++;
                    }
                }
            }
        }
        double denom = (double)n_A + (double)n_B - (double)n_AB;
        double cd = (denom > 0.0) ? (((double)n_A - 2.0 * (double)n_AB) / denom) : 0.0;
        double mcd = (double)n_A * cd;
        long double in_m = max(0.0L, in_paths[u_p] - 1.0L);
        long double out_m = max(0.0L, coh_out_paths[c] - 1.0L);
        double spnp = (double)log1pl(in_m * out_m);

        fout << cohorts[c].pid << "\t" << spnp << "\t" << cd << "\t" << mcd << "\t" << fwd_cnt << "\n";
    }
    return 0;
}
"""

# -----------------------------------------------------------------------------
# C++ Engine 2: Stream g_inventor_disambiguated.tsv.zip -> unique inventor counts
# -----------------------------------------------------------------------------
EXTRACT_INVENTORS_CPP = r"""
#include <bits/stdc++.h>
using namespace std;

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if (argc < 3) return 1;
    unordered_map<string, unordered_set<string>> pid_invs;
    pid_invs.reserve(80000);
    {
        ifstream fin(argv[1]);
        string line;
        while (getline(fin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!line.empty()) pid_invs.emplace(line, unordered_set<string>());
        }
    }
    string line;
    if (!getline(cin, line)) return 2; // skip header
    while (getline(cin, line)) {
        size_t t1 = line.find('\t');
        if (t1 == string::npos) continue;
        size_t t2 = line.find('\t', t1 + 1);
        if (t2 == string::npos) continue;
        size_t t3 = line.find('\t', t2 + 1);
        if (t3 == string::npos) t3 = line.size();

        size_t p_s = 0, p_e = t1;
        if (p_e - p_s >= 2 && line[p_s] == '"' && line[p_e - 1] == '"') { p_s++; p_e--; }
        auto it = pid_invs.find(line.substr(p_s, p_e - p_s));
        if (it != pid_invs.end()) {
            size_t i_s = t2 + 1, i_e = t3;
            if (i_e - i_s >= 2 && line[i_s] == '"' && line[i_e - 1] == '"') { i_s++; i_e--; }
            if (i_e > i_s) it->second.insert(line.substr(i_s, i_e - i_s));
        }
    }
    ofstream fout(argv[2]);
    fout << "patent_id\tinventor_team_size\n";
    for (const auto& kv : pid_invs) {
        fout << kv.first << "\t" << kv.second.size() << "\n";
    }
    return 0;
}
"""


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def ensure_inventor_counts(
    df_cohort: pd.DataFrame,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Streams g_inventor_disambiguated.tsv.zip via C++ to count unique inventor_ids per patent."""
    cache_path = interim_dir / "filtered_inventor_counts.parquet"
    coh_pids = set(df_cohort["patent_id"].astype(str))
    if cache_path.exists() and not overwrite_cache:
        df_cached = pq.read_table(cache_path).to_pandas()
        df_cached["patent_id"] = df_cached["patent_id"].astype(str)
        if coh_pids.issubset(set(df_cached["patent_id"])):
            logger.info(f"Loading cached inventor counts from {cache_path}...")
            return df_cached[df_cached["patent_id"].isin(coh_pids)].copy()

    inv_zip = asset_dir / "g_inventor_disambiguated.tsv.zip"
    assert inv_zip.exists(), f"Missing {inv_zip}"
    t0 = time.time()
    logger.info(f"Streaming {inv_zip} via C++ extractor for unique inventor_team_size...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pids_txt = tmp / "inv_pids.txt"
        out_tsv = tmp / "inv_counts.tsv"
        df_cohort["patent_id"].astype(str).drop_duplicates().to_csv(pids_txt, index=False, header=False)
        bin_path = compile_cpp_helper(EXTRACT_INVENTORS_CPP, tmp / "extract_inventors")
        with subprocess.Popen(["unzip", "-p", str(inv_zip)], stdout=subprocess.PIPE) as p_uz:
            subprocess.run([str(bin_path), str(pids_txt), str(out_tsv)], stdin=p_uz.stdout, check=True)
            p_uz.stdout.close()
        df_inv = pd.read_csv(out_tsv, sep="\t", dtype={"patent_id": str, "inventor_team_size": int})

    df_inv.to_parquet(cache_path, index=False)
    matched = (df_inv["inventor_team_size"] > 0).sum()
    logger.info(
        f"Cached inventor counts for {matched:,} / {len(coh_pids):,} cohort patents in {time.time() - t0:.2f}s."
    )
    return df_inv


def ensure_patex_app_meta(
    df_cohort: pd.DataFrame,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Extracts and caches application_number, filing_date, and small_entity_indicator from PatEx."""
    cache_path = interim_dir / "filtered_patex_app_meta.parquet"
    if cache_path.exists() and not overwrite_cache:
        logger.info(f"Loading cached PatEx application metadata from {cache_path}...")
        df_app = pq.read_table(cache_path).to_pandas()
        df_app["patent_id"] = df_app["patent_id"].astype(str)
        return df_app

    app_zip = asset_dir / "application_data.csv.zip"
    assert app_zip.exists(), f"Missing {app_zip}"
    t0 = time.time()
    logger.info(f"Streaming {app_zip} for application_number, filing_date, small_entity_indicator...")
    coh_pids = set(df_cohort["patent_id"].astype(str))
    rows = []
    with zipfile.ZipFile(app_zip) as z:
        with z.open(z.namelist()[0]) as f:
            for ch in pd.read_csv(
                f,
                usecols=["application_number", "patent_number", "filing_date", "small_entity_indicator"],
                chunksize=500_000,
                dtype=str,
            ):
                ch["patent_id"] = ch["patent_number"].fillna("").str.strip().str.lstrip("0")
                sub = ch[ch["patent_id"].isin(coh_pids)][
                    ["patent_id", "application_number", "filing_date", "small_entity_indicator"]
                ]
                if len(sub):
                    rows.append(sub)
    df_app = pd.concat(rows, ignore_index=True).drop_duplicates(subset=["patent_id"])
    df_app.to_parquet(cache_path, index=False)
    logger.info(
        f"Cached PatEx app metadata ({len(df_app):,} / {len(coh_pids):,} matched) in {time.time() - t0:.2f}s."
    )
    return df_app


def _count_syllables(word: str) -> int:
    """Heuristic English syllable counter for SMOG polysyllable detection."""
    w = word.lower()
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    if w.startswith("y"):
        w = w[1:]
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def _clean_pdf_text(pdf_path: Path) -> str:
    """Extracts PDF text and repairs kerning letter-splits, joined tokens, and line-break hyphens."""
    assert pdf_path.exists(), f"Missing PDF document: {pdf_path}"
    reader = PdfReader(str(pdf_path))
    pages_txt = []
    for p in reader.pages:
        t = (p.extract_text() or "").replace("\xa0", " ")
        lines = []
        for raw_line in t.splitlines():
            s = raw_line.replace("\t", " \x01 ")
            s = re.sub(
                r"(?<![A-Za-z])(?:[A-Za-z] ){2,}[A-Za-z](?![A-Za-z])",
                lambda m: m.group(0).replace(" ", ""),
                s,
            )
            s = s.replace("\x01", " ")
            s = re.sub(r"\s+", " ", s).strip()
            if not s or s == "July 2015 Update Appendix 1: Examples" or re.match(r"^\d{1,2}$", s):
                continue
            if "Federal Register / Vol. 79, No. 241" in s:
                continue
            if s.startswith(("VerDate Sep", "ER16DE14", "tkelley on DSK")):
                continue
            for pat, rep in [
                (r"\bs\s+aid\b", "said"),
                (r"\bt\s+he\b", "the"),
                (r"\bc\s+hemical\b", "chemical"),
                (r"\bnatu\s+ral\b", "natural"),
                (r"\bact\s+ivat\s+ion\b", "activation"),
                (r"implementedmethodofresizing", "implemented method of resizing"),
                (r"textualinformationwithinawindow", "textual information within a window"),
                (r"scal\s+edtextualinformation", "scaled textual information"),
                (r"bya\s+p\s+rocessor", "by a processor"),
            ]:
                s = re.sub(pat, rep, s)
            lines.append(s)
        pages_txt.append("\n".join(lines))
    full = "\n".join(pages_txt)
    return re.sub(r"[\-\u2010]\s*\n\s*", "-", full)


def extract_4_category_eligibility_claims(
    sample_pdf_path: Path,
    guidance_pdf_path: Path,
    logger: logging.Logger,
) -> Dict[str, List[str]]:
    """
    Parses the USPTO Subject Matter Eligibility PDFs into the 4 abstract idea categories:
      - `economic`: Fundamental economic practices (Alice, Bilski, Dealertrack, buySAFE, Ultramercial)
      - `human`: Certain methods of organizing human activities (Planet Bingo, Ex22, Alice)
      - `idea`: An idea 'of itself' (Ex21 Stock Quotes, Ex22 Meal Planning, SmartGene, Cyberfone)
      - `math`: Mathematical relationships/formulas (Ex23, Ex24 Flook, Ex25 Diehr, Mackay, Benson, SiRF, Research Corp, Digitech)
    """
    logger.info("Parsing USPTO Eligibility PDFs for 4-category abstract idea sample claims...")
    t1 = _clean_pdf_text(sample_pdf_path)
    t2 = _clean_pdf_text(guidance_pdf_path)

    def _between(txt: str, start_pat: str, end_pat: str) -> str:
        m = re.search(f"(?:{start_pat})(.*?)(?:{end_pat})", txt, re.S)
        return m.group(1).strip() if (m and m.group(1) is not None) else ""

    ex6 = _between(t2, r"Example 6\. Alice Corp\.", r"IV\. Summaries of Court Decisions")
    econ_named = {
        "Alice_Claim33": _between(ex6, r"Claim 33\.", r"45\s*\nAnalysis:|Analysis:"),
        "Alice_Claim26": _between(ex6, r"Claim 26\.", r"Analysis:"),
        "Bilski_Claim1": _between(
            _between(t2, r"5\. Bilski v\. Kappos", r"B\. Abstract Idea Decisions"),
            r"Claim 1\.",
            r"The claim explains",
        ),
        "Dealertrack_Claim1": _between(
            _between(t2, r"3\. Dealertrack Inc\. v\. Huber", r"The court reduced"),
            r"Claim 1\.",
            r"$",
        ),
        "buySAFE_Claim1": _between(
            _between(t2, r"3\. buySAFE, Inc\.", r"Relying on Bilski"),
            r"Claim 1\.",
            r"Claim 14\.",
        ),
        "buySAFE_Claim14": _between(
            _between(t2, r"3\. buySAFE, Inc\.", r"Relying on Bilski"),
            r"Claim 14\.",
            r"$",
        ),
        "Ultramercial_Claim1": _between(
            _between(t2, r"4\. Ultramercial, LLC", r"Using the Alice Corp\. framework"),
            r"Claim 1:",
            r"$",
        ),
    }

    ex21 = _between(t1, r"21\. Transmission Of Stock Quote Data", r"22\. Graphical User Interface")
    ex22 = _between(t1, r"22\. Graphical User Interface For Meal Planning", r"23\. Graphical User Interface")
    ex22_claim2 = _between(ex22, r"Claim\s*\n\s*2\.", r"\nAnalysis")

    human_named = {
        "PlanetBingo_Claim1": _between(
            _between(t2, r"2\. Planet Bingo, LLC", r"The court found the claims"),
            r"Claim 1\.",
            r"$",
        ),
        "Ex22_Claim2": ex22_claim2,
        "Alice_Claim33": econ_named["Alice_Claim33"],
        "Alice_Claim26": econ_named["Alice_Claim26"],
    }

    idea_named = {
        "Ex21_Claim1": _between(ex21, r"Claims\s*\n\s*1\.", r"\n2\. A method of distributing"),
        "Ex21_Claim2": "A method of distributing " + _between(ex21, r"2\. A method of distributing", r"\nAnalysis"),
        "Ex22_Claim2": ex22_claim2,
        "SmartGene_Claim1": _between(
            _between(t2, r"4\. SmartGene, Inc\.", r"The claims set forth"),
            r"Claim 1\.",
            r"$",
        ),
        "Cyberfone_Claim1": _between(
            _between(t2, r"5\. Cyberfone Systems", r"Using categories"),
            r"Claim 1\.",
            r"$",
        ),
    }

    ex23 = _between(t1, r"23\. Graphical User Interface For Relocating", r"Analysis")
    ex23_claims = ex23[ex23.rfind("Claims"):] if "Claims" in ex23 else ex23
    ex24 = _between(t1, r"24\. Updating Alarm Limits", r"Analysis")
    ex25 = _between(t1, r"25\. Rubber Manufacturing", r"Analysis")
    math_named = {
        "Ex23_Claim2": "A computer-" + _between(ex23_claims, r"2\s*\.\s*A computer\s*[\-\u2010]?\s*", r"3\s*\.\s*A computer"),
        "Ex23_Claim3": "A computer-" + _between(ex23_claims, r"3\s*\.\s*A computer\s*[\-\u2010]?\s*", r"4\.\s*A computer"),
        "Ex24_Flook_Claim1": _between(ex24, r"Claim\s*\n\s*1\.", r"$"),
        "Ex25_Diehr_Claim1": _between(ex25, r"Claims\s*\n\s*1\.", r"\n2\. A non"),
        "Ex25_Diehr_Claim2": "A non-" + _between(ex25, r"2\. A non\s*[\-\u2010]?\s*", r"$"),
        "MackayRadio_Claim15": _between(
            _between(t2, r"3\. Mackay Radio", r"The claim is to an antenna"),
            r"Claim 15\.",
            r"$",
        ),
        "Benson_Claim8": _between(
            _between(t2, r"4\. Gottschalk v\. Benson", r"The claim recites a process"),
            r"Claim 8\.",
            r"$",
        ),
        "SiRF_Claim1": _between(
            _between(t2, r"1\. SiRF Technology v\. ITC", r"GPS is a satellite"),
            r"Claim 1\.",
            r"$",
        ),
        "ResearchCorp_Claim1": _between(
            _between(t2, r"2\. Research Corp\. Tech\.", r"The claim is to digital"),
            r"Claim 1\.",
            r"$",
        ),
        "Digitech_Claim10": _between(
            _between(t2, r"1\. Digitech Image Tech\.", r"The court found"),
            r"Claim 10\.",
            r"$",
        ),
    }

    categories = {
        "economic": econ_named,
        "human": human_named,
        "idea": idea_named,
        "math": math_named,
    }
    for cat, mapping in categories.items():
        for name, text in mapping.items():
            assert len(text) > 50, f"Failed to extract claim {cat}/{name} (len={len(text)})"

    logger.info(
        "  Extracted USPTO sample claims: "
        + ", ".join(f"{cat}={len(m)}" for cat, m in categories.items())
    )
    return {cat: list(m.values()) for cat, m in categories.items()}


def compute_claim_text_27_metrics(
    df_cohort: pd.DataFrame,
    asset_dir: Path,
    doc_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Computes static claim-based features (patent_claims, claim_length,
    4 TF-IDF abstractness scores, readability_clindex, readability_smog) and caches them.
    """
    logger.info("=" * 75)
    logger.info("PHASE 1: Claim-Text Indicators (Claims, Length, 4 Abstractness, CLIndex, SMOG)")
    logger.info("=" * 75)

    cache_path = interim_dir / "filtered_claim_text_27_metrics.parquet"
    coh_pids = set(df_cohort["patent_id"].astype(str))
    if cache_path.exists() and not overwrite_cache:
        df_cached = pq.read_table(cache_path).to_pandas()
        df_cached["patent_id"] = df_cached["patent_id"].astype(str)
        if coh_pids.issubset(set(df_cached["patent_id"])):
            logger.info(f"Loading cached claim-text metrics from {cache_path}...")
            return df_cached[df_cached["patent_id"].isin(coh_pids)].copy()

    claims_cache = interim_dir / "filtered_patent_claims.parquet"
    assert claims_cache.exists(), f"Missing cached claim text parquet: {claims_cache}"
    df_cl = pq.read_table(claims_cache).to_pandas()
    df_cl["patent_id"] = df_cl["patent_id"].astype(str)
    df_cl = df_cl[df_cl["patent_id"].isin(coh_pids)].sort_values(["patent_id", "claim_no"]).reset_index(drop=True)
    df_cl["claim_clean"] = df_cl["claim_txt"].fillna("").str.replace(r"^\s*\d+\.\s*", "", regex=True)

    # 1. Abstractness across all 4 USPTO categories
    t0 = time.time()
    ref_cats = extract_4_category_eligibility_claims(
        asset_dir / "sample-claims-july-2015.pdf",
        doc_dir / "July 2015 Update on Subject Matter Eligibility.pdf",
        logger,
    )
    claim_texts = df_cl["claim_clean"].tolist()
    logger.info(f"Fitting TfidfVectorizer across {len(claim_texts):,} individual cohort claims...")
    vec = TfidfVectorizer(stop_words="english", lowercase=True, min_df=2, dtype=np.float32)
    X_claims = vec.fit_transform(claim_texts)
    for cat, sample_list in ref_cats.items():
        X_ref = vec.transform(sample_list)
        df_cl[f"sim_{cat}"] = (X_claims @ X_ref.T).toarray().max(axis=1).astype(np.float64)

    abs_agg = (
        df_cl.groupby("patent_id")[["sim_economic", "sim_human", "sim_idea", "sim_math"]]
        .max()
        .reset_index()
        .rename(
            columns={
                "sim_economic": "abstractness_economic",
                "sim_human": "abstractness_human",
                "sim_idea": "abstractness_idea",
                "sim_math": "abstractness_math",
            }
        )
    )
    logger.info(f"Computed 4-category TF-IDF abstractness scores in {time.time() - t0:.2f}s.")

    # 2. Patent claims count, Claim length, SMOG, Coleman-Liau per patent
    t1 = time.time()
    sent_pat = re.compile(r"(?<!e\.g)(?<!i\.e)(?<!U\.S)[.!?]+(?:\s|$)")
    word_pat = re.compile(r"[A-Za-z]+")
    df_cl["n_words_ws"] = df_cl["claim_clean"].str.split().str.len()
    df_cl["n_sents"] = df_cl["claim_clean"].apply(lambda s: max(1, len(sent_pat.findall(s))))

    syl_cache: Dict[str, int] = {}
    pids_out, claims_cnt_out, claim_len_out, smog_out, cli_out = [], [], [], [], []
    pids_arr = df_cl["patent_id"].values
    texts_arr = df_cl["claim_clean"].values
    wcnt_arr = df_cl["n_words_ws"].values
    scnt_arr = df_cl["n_sents"].values

    n_rows = len(df_cl)
    start = 0
    while start < n_rows:
        pid = pids_arr[start]
        end = start + 1
        while end < n_rows and pids_arr[end] == pid:
            end += 1

        n_claims = end - start
        total_words_ws = int(wcnt_arr[start:end].sum())
        total_sents = int(scnt_arr[start:end].sum())
        joined = " ".join(texts_arr[start:end])

        alpha_tokens = word_pat.findall(joined)
        n_alpha = max(1, len(alpha_tokens))
        letters = 0
        polysyl = 0
        for tok in alpha_tokens:
            letters += len(tok)
            cnt = syl_cache.get(tok)
            if cnt is None:
                cnt = _count_syllables(tok)
                if len(syl_cache) < 250_000:
                    syl_cache[tok] = cnt
            if cnt >= 3:
                polysyl += 1

        smog = 1.0430 * math.sqrt(polysyl * (30.0 / max(1, total_sents))) + 3.1291
        L = (letters / n_alpha) * 100.0
        S = (total_sents / n_alpha) * 100.0
        clindex = 0.0588 * L - 0.296 * S - 15.8

        pids_out.append(pid)
        claims_cnt_out.append(n_claims)
        claim_len_out.append(total_words_ws)
        smog_out.append(smog)
        cli_out.append(clindex)
        start = end

    read_df = pd.DataFrame({
        "patent_id": pids_out,
        "patent_claims": claims_cnt_out,
        "claim_length": claim_len_out,
        "readability_clindex": cli_out,
        "readability_smog": smog_out,
    })
    out_df = read_df.merge(abs_agg, on="patent_id", how="inner")
    out_df.to_parquet(cache_path, index=False)
    logger.info(
        f"Computed and cached claim-text metrics for {len(out_df):,} patents in {time.time() - t1:.2f}s."
    )
    return out_df


def compute_citation_network_27(
    df_cohort: pd.DataFrame,
    cutoff_days: int,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Computes dynamic cd, mcd, and spnp across the full 152.6M-edge USPTO citation DAG."""
    logger.info("=" * 75)
    logger.info(f"PHASE 2: Citation Network Indicators (cd, mcd, spnp | cutoff={cutoff_days}d)")
    logger.info("=" * 75)

    cache_path = interim_dir / f"filtered_citation_network_27_d{cutoff_days}.parquet"
    if cache_path.exists() and not overwrite_cache:
        logger.info(f"Loading cached 27-feature citation network indicators from {cache_path}...")
        df_net = pq.read_table(cache_path).to_pandas()
        df_net["patent_id"] = df_net["patent_id"].astype(str)
        return df_net

    g_patent_zip = asset_dir / "g_patent.tsv.zip"
    g_cite_zip = asset_dir / "g_us_patent_citation.tsv.zip"
    us_cit_cache = interim_dir / "filtered_us_citations.parquet"
    assert g_patent_zip.exists(), f"Missing {g_patent_zip}"
    assert g_cite_zip.exists(), f"Missing {g_cite_zip}"
    assert us_cit_cache.exists(), f"Missing {us_cit_cache}"

    t0 = time.time()
    df_us = pq.read_table(us_cit_cache, columns=["patent_id", "citation_id"]).to_pandas()
    coh_pids = set(df_cohort["patent_id"].astype(str))
    bwd_refs = df_us[df_us["patent_id"].astype(str).isin(coh_pids)]["citation_id"].astype(str).drop_duplicates()

    g_dt = pd.to_datetime(df_cohort["patent_date"])
    c_dt = g_dt + pd.to_timedelta(cutoff_days, unit="D")
    cutoffs_df = pd.DataFrame({
        "pid": df_cohort["patent_id"].astype(str),
        "g_ymd": g_dt.dt.strftime("%Y%m%d"),
        "c_ymd": c_dt.dt.strftime("%Y%m%d"),
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cutoffs_tsv = tmp / "cohort_cutoffs.tsv"
        bwd_txt = tmp / "bwd_refs.txt"
        out_tsv = tmp / "net_out.tsv"

        cutoffs_df.to_csv(cutoffs_tsv, sep="\t", index=False, header=False)
        bwd_refs.to_csv(bwd_txt, index=False, header=False)

        bin_path = compile_cpp_helper(CITE_NET_27_CPP, tmp / "cite_net_27")
        logger.info("Running full USPTO DAG traversal (SPNP, CD, mCD)...")
        subprocess.run(
            [str(bin_path), str(g_patent_zip), str(g_cite_zip), str(cutoffs_tsv), str(bwd_txt), str(out_tsv)],
            check=True,
        )
        df_net = pd.read_csv(out_tsv, sep="\t", dtype={"patent_id": str})

    df_net.to_parquet(cache_path, index=False)
    logger.info(f"Computed and cached {len(df_net):,} network records in {time.time() - t0:.2f}s.")
    return df_net


def compute_examination_indicators(
    df_cohort: pd.DataFrame,
    cutoff_days: int,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Computes Static PatEx metadata (`small_entity`, `patent_examination_duration`) and
    the 4 Table-4 examination indicators (`appeals`, `log_count`, `log_duration`, `final_rejections`)
    using `event_codes.csv.zip`.
    """
    logger.info("=" * 75)
    logger.info("PHASE 3: PatEx Examination & Metadata Indicators (Stage/Cutoff Leak-Free)")
    logger.info("=" * 75)

    df_app = ensure_patex_app_meta(df_cohort, asset_dir, interim_dir, overwrite_cache, logger)
    fapp_fallback = pq.read_table(interim_dir / "filtered_application.parquet").to_pandas()
    fapp_fallback["patent_id"] = fapp_fallback["patent_id"].astype(str)

    tx_cache = interim_dir / "filtered_transactions.parquet"
    assert tx_cache.exists(), f"Missing {tx_cache}"
    df_tx = pq.read_table(tx_cache).to_pandas()

    ev_zip = asset_dir / "event_codes.csv.zip"
    assert ev_zip.exists(), f"Missing {ev_zip}"
    with zipfile.ZipFile(ev_zip) as z:
        with z.open(z.namelist()[0]) as f:
            df_codes = pd.read_csv(f, dtype=str)

    desc_l = df_codes["event_desc"].fillna("").str.lower()
    appeal_codes: Set[str] = set(df_codes[desc_l.str.contains("appeal", na=False)]["event_cd"].str.strip())
    # Exclude non-final, response, and redundant 'Mail ...' mirror codes for exact integer final rejection counts
    fr_mask = (
        desc_l.str.contains("final rejection", na=False)
        & ~desc_l.str.contains("non-final", na=False)
        & ~desc_l.str.contains("response", na=False)
        & ~desc_l.str.startswith("mail ")
    )
    final_rej_codes: Set[str] = set(df_codes[fr_mask]["event_cd"].str.strip())
    assert "CTFR" in final_rej_codes and "N/AP" in appeal_codes
    logger.info(
        f"Event dictionary mapping: {len(appeal_codes)} appeal codes, "
        f"{len(final_rej_codes)} final rejection action codes ({sorted(final_rej_codes)})"
    )

    # 1. small_entity and patent_examination_duration
    meta = df_cohort[["patent_id", "patent_date"]].merge(
        df_app[["patent_id", "application_number", "filing_date", "small_entity_indicator"]],
        on="patent_id",
        how="left",
    ).merge(
        fapp_fallback[["patent_id", "filing_date"]].rename(columns={"filing_date": "filing_date_pv"}),
        on="patent_id",
        how="left",
    )
    meta["effective_filing_date"] = meta["filing_date"].fillna(meta["filing_date_pv"])
    exam_days = (
        pd.to_datetime(meta["patent_date"], errors="coerce")
        - pd.to_datetime(meta["effective_filing_date"], errors="coerce")
    ).dt.days
    meta["patent_examination_duration"] = exam_days.clip(lower=0).astype(float)

    ind_upper = meta["small_entity_indicator"].astype(str).str.strip().str.upper()
    meta["small_entity"] = np.where(
        meta["small_entity_indicator"].isna(),
        np.nan,
        np.where(ind_upper.isin(["SMALL", "MICRO"]), 1.0, 0.0),
    )

    # 2. Transactions join with leak-free cutoff guardrail:
    # Filter maintenance/expiration codes (M*/F*/EXP*) and cap PatEx window <= 9.0y (3287d)
    # to eliminate Stage 3 outcome codes (e.g. M1553) and the 2023-06-09 archive ceiling.
    tx_cutoff_days = min(cutoff_days, int(round(9.0 * 365.25)))
    logger.info(f"PatEx transaction horizon capped cleanly at {tx_cutoff_days} days (non-maintenance events).")

    meta_linked = meta[meta["application_number"].notna()][["patent_id", "patent_date", "application_number"]].copy()
    meta_linked["cutoff_dt"] = pd.to_datetime(meta_linked["patent_date"]) + pd.to_timedelta(tx_cutoff_days, unit="D")

    ec_clean = df_tx["event_code"].fillna("").astype(str).str.strip()
    ec_upper = ec_clean.str.upper()
    tx_sub = df_tx[~ec_upper.str.match(r"^(M\d+|F\d+|EXP)")].copy()
    tx_sub["ec"] = ec_clean.loc[tx_sub.index]
    tx_sub["rdate"] = pd.to_datetime(tx_sub["recorded_date"], errors="coerce")

    tx_m = tx_sub.merge(
        meta_linked[["application_number", "patent_id", "cutoff_dt"]],
        on="application_number",
        how="inner",
    )
    tx_m = tx_m[tx_m["rdate"].notna() & (tx_m["rdate"] <= tx_m["cutoff_dt"])].copy()
    tx_m["is_appeal"] = tx_m["ec"].isin(appeal_codes).astype(int)
    tx_m["is_final_rej"] = tx_m["ec"].isin(final_rej_codes).astype(int)

    tx_agg = (
        tx_m.groupby("patent_id")
        .agg(
            appeals=("is_appeal", "sum"),
            final_rejections=("is_final_rej", "sum"),
            log_count=("rdate", "size"),
            min_rdate=("rdate", "min"),
            max_rdate=("rdate", "max"),
        )
        .reset_index()
    )
    tx_agg["log_duration"] = (tx_agg["max_rdate"] - tx_agg["min_rdate"]).dt.days.clip(lower=0).astype(float)

    out = meta[["patent_id", "small_entity", "patent_examination_duration"]].merge(
        tx_agg[["patent_id", "appeals", "log_count", "log_duration", "final_rejections"]],
        on="patent_id",
        how="left",
    )
    return out


def compute_baseline_bibliometrics_and_family(
    df_cohort: pd.DataFrame,
    cutoff_years: float,
    cutoff_days: int,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Computes remaining Table-3 baseline indicators:
      patent_scope, family_size_countries, family_size_us, forward_citations,
      backward_citations, non_patent_citations, originality_cpc, generality_cpc,
      technology_cycle_time, inventor_team_size
    """
    logger.info("=" * 75)
    logger.info("PHASE 4: Bibliometric, CPC, Family Size & Inventor Indicators")
    logger.info("=" * 75)

    coh_pids = set(df_cohort["patent_id"].astype(str))
    patent_date_map = dict(zip(df_cohort["patent_id"].astype(str), df_cohort["patent_date"].astype(str)))

    # 1. patent_scope (4-digit CPC subclass count)
    cpc_df = pq.read_table(interim_dir / "filtered_cpc.parquet", columns=["patent_id", "cpc_subclass"]).to_pandas()
    cpc_df["patent_id"] = cpc_df["patent_id"].astype(str)
    scope_df = (
        cpc_df[cpc_df["patent_id"].isin(coh_pids)]
        .groupby("patent_id")["cpc_subclass"]
        .nunique()
        .reset_index(name="patent_scope")
    )

    # 2. family_size_countries & family_size_us from patent_bigquery_lai_features.csv
    bq_path = asset_dir / "patent_bigquery_lai_features.csv"
    assert bq_path.exists(), f"Missing {bq_path}"
    df_bq = pd.read_csv(bq_path, dtype={"patent_id": str})
    if cutoff_years < 2.0:
        win_suffix = "0y"
    elif cutoff_years < 3.0:
        win_suffix = "2y"
    elif cutoff_years < 5.0:
        win_suffix = "3y"
    else:
        win_suffix = "5y"
    c_col = f"fam_countries_pub_{win_suffix}"
    us_col = f"fam_us_apps_pub_{win_suffix}"
    fam_df = df_bq[df_bq["patent_id"].isin(coh_pids)][["patent_id", c_col, us_col]].rename(
        columns={c_col: "family_size_countries", us_col: "family_size_us"}
    )
    logger.info(
        f"Family size snapshot mapped for cutoff={cutoff_years:.2f}y -> '{win_suffix}' "
        f"({c_col}, {us_col}), matched {len(fam_df):,} / {len(coh_pids):,}."
    )

    # 3. non_patent_citations from filtered_other_reference.parquet
    oref = pq.read_table(interim_dir / "filtered_other_reference.parquet").to_pandas()
    oref["patent_id"] = oref["patent_id"].astype(str)
    npl_df = oref[oref["patent_id"].isin(coh_pids)][["patent_id", "npl_count"]].rename(
        columns={"npl_count": "non_patent_citations"}
    )

    # 4. inventor_team_size from g_inventor_disambiguated.tsv.zip
    inv_df = ensure_inventor_counts(df_cohort, asset_dir, interim_dir, overwrite_cache, logger)

    # 5. backward_citations, originality_cpc, technology_cycle_time, forward_citations, generality_cpc
    df_us = pq.read_table(
        interim_dir / "filtered_us_citations.parquet",
        columns=["patent_id", "citation_id", "citation_date"],
    ).to_pandas()
    df_us["patent_id"] = df_us["patent_id"].astype(str)
    df_us["citation_id"] = df_us["citation_id"].astype(str)

    bwd_df = df_us[df_us["patent_id"].isin(coh_pids)].drop_duplicates(subset=["patent_id", "citation_id"]).copy()
    fwd_df = df_us[df_us["citation_id"].isin(coh_pids)].drop_duplicates(subset=["patent_id", "citation_id"]).copy()

    cpc_cache = interim_dir / "filtered_citation_cpc.parquet"
    assert cpc_cache.exists(), f"Missing cached CPC map: {cpc_cache}"
    df_cpc_map = pq.read_table(cpc_cache).to_pandas()
    primary_cpc = dict(zip(df_cpc_map["patent_id"].astype(str), df_cpc_map["cpc_subclass"].astype(str)))

    cd_cache = interim_dir / "filtered_citing_grant_dates.parquet"
    assert cd_cache.exists(), f"Missing cached citing grant dates: {cd_cache}"
    df_cd = pq.read_table(cd_cache).to_pandas()
    citing_dates = dict(zip(df_cd["patent_id"].astype(str), df_cd["citing_date"].astype(str)))

    bwd_df["focal_dt"] = pd.to_datetime(bwd_df["patent_id"].map(patent_date_map), errors="coerce")
    bwd_df["cited_dt"] = pd.to_datetime(bwd_df["citation_date"], errors="coerce")
    bwd_df["lag_days"] = (bwd_df["focal_dt"] - bwd_df["cited_dt"]).dt.days

    bwd_groups: Dict[str, List[Tuple[str, float]]] = collections.defaultdict(list)
    for pid, cid, lag in zip(bwd_df["patent_id"], bwd_df["citation_id"], bwd_df["lag_days"]):
        bwd_groups[pid].append((cid, lag))

    bwd_records = []
    for pid, refs in bwd_groups.items():
        cpc_cnt = collections.defaultdict(int)
        lags = []
        for cid, lag in refs:
            ccls = primary_cpc.get(cid)
            if ccls:
                cpc_cnt[ccls] += 1
            if pd.notna(lag) and lag >= 0:
                lags.append(float(lag))
        tot_cpc = sum(cpc_cnt.values())
        orig_cpc = (1.0 - sum((cnt / tot_cpc) ** 2 for cnt in cpc_cnt.values())) if tot_cpc > 0 else 0.0
        cycle_days = float(np.median(lags)) if lags else 0.0
        bwd_records.append((pid, len(refs), round(orig_cpc, 6), round(cycle_days, 2)))

    df_bwd_feat = pd.DataFrame(
        bwd_records,
        columns=["patent_id", "backward_citations", "originality_cpc", "technology_cycle_time"],
    )

    fwd_df["focal_dt"] = pd.to_datetime(fwd_df["citation_id"].map(patent_date_map), errors="coerce")
    fwd_df["citing_dt"] = pd.to_datetime(
        fwd_df["patent_id"].map(lambda p: citing_dates.get(p, patent_date_map.get(p))), errors="coerce"
    )
    fwd_df["diff_days"] = (fwd_df["citing_dt"] - fwd_df["focal_dt"]).dt.days
    fwd_win = fwd_df[(fwd_df["diff_days"] >= 0) & (fwd_df["diff_days"] <= cutoff_days)]

    fwd_groups: Dict[str, List[str]] = collections.defaultdict(list)
    for focal_pid, citing_pid in zip(fwd_win["citation_id"], fwd_win["patent_id"]):
        fwd_groups[focal_pid].append(citing_pid)

    fwd_records = []
    for focal_pid, c_list in fwd_groups.items():
        cpc_cnt = collections.defaultdict(int)
        for citing_pid in c_list:
            ccls = primary_cpc.get(citing_pid)
            if ccls:
                cpc_cnt[ccls] += 1
        tot_cpc = sum(cpc_cnt.values())
        gen_cpc = (1.0 - sum((cnt / tot_cpc) ** 2 for cnt in cpc_cnt.values())) if tot_cpc > 0 else 0.0
        fwd_records.append((focal_pid, len(c_list), round(gen_cpc, 6)))

    df_fwd_feat = pd.DataFrame(
        fwd_records,
        columns=["patent_id", "forward_citations", "generality_cpc"],
    )

    res = (
        df_cohort[["patent_id"]]
        .merge(scope_df, on="patent_id", how="left")
        .merge(fam_df, on="patent_id", how="left")
        .merge(df_fwd_feat, on="patent_id", how="left")
        .merge(df_bwd_feat, on="patent_id", how="left")
        .merge(npl_df, on="patent_id", how="left")
        .merge(inv_df, on="patent_id", how="left")
    )
    for int_col in ["backward_citations", "forward_citations", "non_patent_citations"]:
        res[int_col] = res[int_col].fillna(0).astype(int)
    for flt_col in ["originality_cpc", "generality_cpc", "technology_cycle_time"]:
        res[flt_col] = res[flt_col].fillna(0.0).astype(float)
    res["patent_scope"] = res["patent_scope"].astype(int)
    res["family_size_countries"] = res["family_size_countries"].astype(int)
    res["family_size_us"] = res["family_size_us"].astype(int)
    res["inventor_team_size"] = res["inventor_team_size"].astype(int)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Engineer all 27 Lai et al. (2026) patent value features with temporal cutoffs."
    )
    parser.add_argument("--cutoff-years", type=float, default=11.5, help="Dynamic feature horizon in years post-grant (default: 11.5).")
    parser.add_argument("--cohort-file", type=Path, default=Path("data/interim/cohort_patents.parquet"))
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--doc-dir", type=Path, default=Path("doc"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--output-file", type=Path, default=Path("data/processed/lai_2026_27_features.parquet"))
    parser.add_argument("--stats-output", type=Path, default=Path("data/processed/lai_2026_27_descriptive_stats.csv"))
    parser.add_argument("--overwrite-cache", action="store_true")
    args = parser.parse_args()

    logger = setup_logger()
    t_start = time.time()
    cutoff_days = int(round(args.cutoff_years * 365.25))

    logger.info("=" * 80)
    logger.info("LAI, WEI, & HWANG (2026) COMPLETE 27-INDICATOR FEATURE PIPELINE")
    logger.info(f"Dynamic Cutoff Horizon: {args.cutoff_years:.2f} years ({cutoff_days} days)")
    logger.info("=" * 80)

    assert args.cohort_file.exists(), f"Missing cohort file: {args.cohort_file}"
    df_coh_raw = pq.read_table(
        args.cohort_file,
        columns=["patent_id", "patent_date", "grant_year", "is_baseline_2010", "label_year12"],
    ).to_pandas()
    df_coh_raw["patent_id"] = df_coh_raw["patent_id"].astype(str)

    # Restrict strictly to labeled Stage 3 cohort (2011-2013, N=40,381; 2010 lag records have <NA> labels)
    eval_mask = (~df_coh_raw["is_baseline_2010"]) & (df_coh_raw["label_year12"].notna())
    df_base = df_coh_raw[eval_mask].copy().reset_index(drop=True)
    df_base["grant_year"] = df_base["grant_year"].astype(int)
    df_base["Y3"] = df_base["label_year12"].astype(int)
    logger.info(
        f"Loaded labeled Stage-3 evaluation cohort: N={len(df_base):,} patents "
        f"(Y3=1 Maintained: {(df_base['Y3'] == 1).sum():,}, Y3=0 Abandoned: {(df_base['Y3'] == 0).sum():,})"
    )

    df_text = compute_claim_text_27_metrics(
        df_base, args.asset_dir, args.doc_dir, args.interim_dir, args.overwrite_cache, logger
    )
    df_net = compute_citation_network_27(
        df_base, cutoff_days, args.asset_dir, args.interim_dir, args.overwrite_cache, logger
    )
    df_exam = compute_examination_indicators(
        df_base, cutoff_days, args.asset_dir, args.interim_dir, args.overwrite_cache, logger
    )
    df_bib = compute_baseline_bibliometrics_and_family(
        df_base, args.cutoff_years, cutoff_days, args.asset_dir, args.interim_dir, args.overwrite_cache, logger
    )

    df_final = (
        df_base[["patent_id", "grant_year", "Y3"]]
        .merge(df_bib, on="patent_id", how="left")
        .merge(df_exam, on="patent_id", how="left")
        .merge(df_net[["patent_id", "cd", "mcd", "spnp"]], on="patent_id", how="left")
        .merge(df_text, on="patent_id", how="left")
    )

    ordered_cols = ["patent_id", "grant_year", "Y3"] + ALL_27_FEATURES
    df_final = df_final[ordered_cols].copy()
    assert len(df_final) == len(df_base), f"Row count mismatch: {len(df_final)} vs {len(df_base)}"
    assert len(df_final.columns) == 30, f"Expected 30 columns, got {len(df_final.columns)}"

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df_final, preserve_index=False), args.output_file, compression="snappy")
    logger.info(
        f"Saved 27-feature dataset to {args.output_file}: shape={df_final.shape} "
        f"({args.output_file.stat().st_size / (1024**2):.2f} MB)"
    )

    # Descriptive statistics sanity check table & CSV
    stats_rows = []
    for col in ALL_27_FEATURES:
        s = df_final[col]
        cat, ftype = FEATURE_META[col]
        stats_rows.append({
            "feature": col,
            "category": cat,
            "type": ftype,
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
            "missing_count": int(s.isna().sum()),
            "missing_pct": float(s.isna().mean() * 100.0),
        })
    df_stats = pd.DataFrame(stats_rows)
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    df_stats.to_csv(args.stats_output, index=False)
    logger.info(f"Saved descriptive statistics to {args.stats_output}.")

    print("\n" + "=" * 106)
    print(f"DESCRIPTIVE STATISTICS: ALL 27 LAI ET AL. (2026) INDICATORS (N={len(df_final):,}, cutoff={args.cutoff_years:.2f}y)")
    print("=" * 106)
    print(
        f"{'Feature':<28} | {'Category':<16} | {'Type':<7} | {'Mean':>10} | "
        f"{'S.D.':>10} | {'Min':>9} | {'Max':>11} | {'Miss %':>7}"
    )
    print("-" * 106)
    for r in stats_rows:
        print(
            f"{r['feature']:<28} | {r['category']:<16} | {r['type']:<7} | {r['mean']:>10.4f} | "
            f"{r['std']:>10.4f} | {r['min']:>9.3f} | {r['max']:>11.3f} | {r['missing_pct']:>6.3f}%"
        )
    print("=" * 106 + "\n")
    logger.info(f"Pipeline completed successfully in {time.time() - t_start:.2f}s.")


if __name__ == "__main__":
    main()

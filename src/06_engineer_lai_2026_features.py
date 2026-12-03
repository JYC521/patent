#!/usr/bin/env python3
"""
src/06_engineer_lai_2026_features.py

Extends our baseline Lin (2015) 23-feature dataset by implementing the 12 top-ranked
patent value indicators from Lai, Wei, & Hwang (2026) (Research Policy 55, 105512)
Table 11 while leaving data/processed/lin_2015_features.parquet completely intact.

All 12 newly engineered columns are prefixed with `lai_` and respect a strict causal
cutoff horizon via `--stage` (default Stage 3 = grant_date + 11.5 years) to eliminate
lookahead bias on all dynamic indicators:
  A. Patent-Citation-Network Indicators (2 Features — Dynamic):
     1. lai_spnp                   - ln(SPNP + 1) Search Path Node Pair centrality in full USPTO DAG
     2. lai_cd                     - Funk & Owen-Smith (2017) Consolidation-Disruption Index [-1, 1]
  B. Claim-Text Indicators (4 Features — Static):
     3. lai_readability_smog       - SMOG readability grade index over claim text
     4. lai_readability_clindex    - Coleman-Liau readability index over claim text
     5. lai_abstractness_economic  - Max TF-IDF cosine similarity vs. USPTO Economic abstract claims
     6. lai_abstractness_idea      - Max TF-IDF cosine similarity vs. USPTO Idea 'of itself' claims
  C. Examination-Based Indicator (1 Feature — Dynamic):
     7. lai_log_duration           - ln(days + 1) between earliest and latest PatEx transaction <= cutoff
  D. Lai et al. Exact Baseline Definitions (5 Features — Static/Dynamic):
     8. lai_originality_cpc        - 4-digit CPC subclass HHI dispersion of backward citations (static)
     9. lai_generality_cpc         - 4-digit CPC subclass HHI dispersion of forward citations (dynamic)
    10. lai_tech_cycle_time        - Median citation lag in days across backward citations (static)
    11. lai_claim_length           - Total word count across all claims of focal patent (static)
    12. lai_forward_citations      - Count of forward US citations received up to stage cutoff (dynamic)

Output:
  - data/processed/lin_plus_lai_features.parquet (55,428 rows x 40 columns: 5 meta + 23 Lin + 12 Lai)
"""

import argparse
import collections
import csv
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


STAGE_CUTOFF_YEARS: Dict[int, float] = {
    1: 3.5,   # Year 4 maintenance decision horizon
    2: 7.5,   # Year 8 maintenance decision horizon
    3: 11.5,  # Year 12 maintenance decision horizon (default)
}


def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("06_engineer_lai_2026_features")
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
    subprocess.run(
        ["g++", "-O3", str(src_path), "-o", str(bin_path)],
        check=True,
    )
    return bin_path


# -----------------------------------------------------------------------------
# C++ Engine Source: Full USPTO Citation Network (lai_spnp, lai_cd, fwd_cites)
# -----------------------------------------------------------------------------
CITE_NET_CPP = r"""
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
    if (argc < 6) {
        cerr << "Usage: cite_net <g_patent_zip> <g_cite_zip> <cohort_cutoffs.tsv> <bwd_refs.txt> <out.tsv>\n";
        return 1;
    }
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
    unordered_map<string, uint32_t> coh_map;
    coh_map.reserve(100000);
    {
        ifstream fin(cohort_file);
        string line;
        while (getline(fin, line)) {
            if (line.empty()) continue;
            stringstream ss(line);
            string pid; uint32_t gy, cy;
            ss >> pid >> gy >> cy;
            uint32_t idx = cohorts.size();
            cohorts.push_back({pid, gy, cy, UINT32_MAX});
            coh_map[pid] = idx;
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

    // Track pre-1976 refs cited by cohort patents for exact CD computation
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

    // 4. Forward DP: in_paths[u] = 1 + pre1976_in[u] + sum_{v->u} in_paths[v]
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

    // 6. Compute exact SPNP = ln((in_paths - 1)*(out_paths - 1) + 1), CD_t, and fwd_cites
    vector<uint32_t> stamp_A(N, 0), stamp_B(N, 0);
    ofstream fout(out_file);
    fout << "patent_id\tlai_spnp\tlai_cd\tfwd_cites_net\n";
    fout << setprecision(12);

    for (uint32_t c = 0; c < cohorts.size(); ++c) {
        uint32_t u_p = cohorts[c].node_idx;
        if (u_p == UINT32_MAX) {
            fout << cohorts[c].pid << "\t0.0\t0.0\t0\n";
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
        long double in_m = max(0.0L, in_paths[u_p] - 1.0L);
        long double out_m = max(0.0L, coh_out_paths[c] - 1.0L);
        double lai_spnp = (double)log1pl(in_m * out_m);

        fout << cohorts[c].pid << "\t" << lai_spnp << "\t" << cd << "\t" << fwd_cnt << "\n";
    }
    return 0;
}
"""

# C++ helper to filter transactions.csv.zip
EXTRACT_TX_CPP = r"""
#include <bits/stdc++.h>
using namespace std;
int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    if (argc < 3) return 1;
    unordered_set<string> apps;
    apps.reserve(100000);
    {
        ifstream fin(argv[1]);
        string line;
        while (getline(fin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!line.empty()) apps.insert(line);
        }
    }
    ofstream fout(argv[2]);
    string line;
    if (getline(cin, line)) fout << line << "\n";
    while (getline(cin, line)) {
        size_t pos = line.find(',');
        if (pos != string::npos) {
            size_t s = 0, e = pos;
            if (e > s && line[s] == '"' && line[e-1] == '"') { s++; e--; }
            if (apps.find(line.substr(s, e - s)) != apps.end()) fout << line << "\n";
        }
    }
    return 0;
}
"""

# C++ helper to stream Stata 117 patent_claims_fulltext.dta.zip
EXTRACT_CLAIMS_CPP = r"""
#include <bits/stdc++.h>
using namespace std;

static inline bool read_exact(FILE* fp, void* buf, size_t n) {
    char* p = (char*)buf;
    size_t got = 0;
    while (got < n) {
        size_t r = fread(p + got, 1, n - got, fp);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

static inline void strip_zeros_left(const char* src, int len, string& out) {
    int i = 0;
    while (i < len && src[i] == '0') i++;
    int j = len;
    while (j > i && (src[j-1] == '\0' || src[j-1] == ' ')) j--;
    out.assign(src + i, j - i);
}

#pragma pack(push, 1)
struct ClaimRow {
    char pat_no[8];
    int32_t claim_no;
    uint64_t vo_txt;
    uint64_t vo_dep;
    uint8_t ind_flg;
    char appl_id[17];
};
#pragma pack(pop)

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    unordered_set<string> coh;
    coh.reserve(100000);
    {
        ifstream fin(argv[1]);
        string line;
        while (getline(fin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (!line.empty()) coh.insert(line);
        }
    }
    FILE* fp = stdin;
    setvbuf(fp, nullptr, _IOFBF, 1 << 22);
    vector<char> head(8192);
    if (!read_exact(fp, head.data(), 4096)) return 2;
    string hstr(head.data(), 4096);
    size_t map_pos = hstr.find("<map>");
    size_t data_pos = hstr.find("<data>");
    if (map_pos == string::npos || data_pos == string::npos) return 3;
    uint64_t offsets[14];
    memcpy(offsets, head.data() + map_pos + 5, 112);
    uint64_t data_start = data_pos + 6;
    uint64_t strls_start = offsets[10];
    uint64_t N = (strls_start - 7 - data_start) / sizeof(ClaimRow);

    size_t already = 4096 - data_start;
    const size_t CHUNK_ROWS = 1000000;
    vector<ClaimRow> rows(CHUNK_ROWS);
    memcpy((char*)rows.data(), head.data() + data_start, already);

    struct KeptMeta { string pat_no; int32_t claim_no; uint64_t vo_txt; uint8_t ind_flg; };
    vector<KeptMeta> kept;
    kept.reserve(1500000);
    unordered_set<uint64_t> needed_vos;
    needed_vos.reserve(1500000);

    uint64_t rows_done = 0;
    string pno_str;
    while (rows_done < N) {
        uint64_t take = min((uint64_t)CHUNK_ROWS, N - rows_done);
        size_t bytes_needed = take * sizeof(ClaimRow);
        size_t offset_in_buf = (rows_done == 0) ? already : 0;
        if (bytes_needed > offset_in_buf) {
            if (!read_exact(fp, ((char*)rows.data()) + offset_in_buf, bytes_needed - offset_in_buf)) return 5;
        }
        for (uint64_t i = 0; i < take; i++) {
            strip_zeros_left(rows[i].pat_no, 8, pno_str);
            if (coh.find(pno_str) != coh.end()) {
                kept.push_back({pno_str, rows[i].claim_no, rows[i].vo_txt, rows[i].ind_flg});
                needed_vos.insert(rows[i].vo_txt);
            }
        }
        rows_done += take;
    }

    char tag[15] = {0};
    if (!read_exact(fp, tag, 14) || string(tag, 14) != "</data><strls>") return 6;

    unordered_map<uint64_t, string> strl_map;
    strl_map.reserve(needed_vos.size() + 10);
    char gso[3];
    vector<char> val_buf(1 << 20);
    while (read_exact(fp, gso, 3)) {
        if (gso[0] != 'G' || gso[1] != 'S' || gso[2] != 'O') break;
        uint64_t v_o; uint8_t typ; uint32_t len;
        if (!read_exact(fp, &v_o, 8)) break;
        if (!read_exact(fp, &typ, 1)) break;
        if (!read_exact(fp, &len, 4)) break;
        if (needed_vos.find(v_o) != needed_vos.end()) {
            if (len > val_buf.size()) val_buf.resize(len);
            if (!read_exact(fp, val_buf.data(), len)) break;
            size_t slen = (typ == 130 && len > 0 && val_buf[len-1] == '\0') ? (len - 1) : len;
            string s;
            s.reserve(slen);
            for (size_t k = 0; k < slen; k++) {
                char c = val_buf[k];
                s.push_back((c == '\t' || c == '\n' || c == '\r') ? ' ' : c);
            }
            strl_map.emplace(v_o, move(s));
        } else {
            while (len > 0) {
                size_t chunk = min((size_t)len, val_buf.size());
                if (!read_exact(fp, val_buf.data(), chunk)) { len = 0; break; }
                len -= chunk;
            }
        }
    }

    ofstream fout(argv[2]);
    fout << "patent_id\tclaim_no\tind_flg\tclaim_txt\n";
    for (const auto& m : kept) {
        auto it = strl_map.find(m.vo_txt);
        fout << m.pat_no << "\t" << m.claim_no << "\t" << (int)m.ind_flg << "\t"
             << (it != strl_map.end() ? it->second : "") << "\n";
    }
    return 0;
}
"""


# -----------------------------------------------------------------------------
# Phase 1: Citation Network Indicators (lai_spnp, lai_cd)
# -----------------------------------------------------------------------------
def compute_citation_network_indicators(
    df_cohort: pd.DataFrame,
    cutoff_days: int,
    stage: int,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info(f"PHASE 1: Citation Network Indicators (lai_spnp, lai_cd | cutoff={cutoff_days} days)")
    logger.info("=" * 75)

    cache_path = interim_dir / f"filtered_citation_network_stage{stage}_d{cutoff_days}.parquet"
    if cache_path.exists() and not overwrite_cache:
        logger.info(f"Loading cached citation network indicators from {cache_path}...")
        return pq.read_table(cache_path).to_pandas()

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

        bin_path = compile_cpp_helper(CITE_NET_CPP, tmp / "cite_net")
        logger.info("Executing full 152.6M-edge USPTO citation DAG traversal (SPNP & CD)...")
        subprocess.run(
            [str(bin_path), str(g_patent_zip), str(g_cite_zip), str(cutoffs_tsv), str(bwd_txt), str(out_tsv)],
            check=True,
        )
        df_net = pd.read_csv(out_tsv, sep="\t", dtype={"patent_id": str})

    df_net.to_parquet(cache_path, index=False)
    logger.info(f"Computed and cached {len(df_net):,} network indicator records in {time.time() - t0:.2f}s.")
    return df_net


# -----------------------------------------------------------------------------
# Phase 2: Claim-Text Extraction & Readability / Length / Abstractness
# -----------------------------------------------------------------------------
def ensure_claims_cache(
    df_cohort: pd.DataFrame,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    cache_path = interim_dir / "filtered_patent_claims.parquet"
    if cache_path.exists() and not overwrite_cache:
        logger.info(f"Loading cached cohort claims from {cache_path}...")
        return pq.read_table(cache_path).to_pandas()

    raw_zip = asset_dir / "patent_claims_fulltext.dta.zip"
    assert raw_zip.exists(), f"Missing {raw_zip}"
    t0 = time.time()
    logger.info(f"Streaming {raw_zip} via Stata-117 strL extractor...")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pids_txt = tmp / "coh_pids.txt"
        claims_tsv = tmp / "filtered_claims.tsv"
        df_cohort["patent_id"].astype(str).drop_duplicates().to_csv(pids_txt, index=False, header=False)

        bin_path = compile_cpp_helper(EXTRACT_CLAIMS_CPP, tmp / "extract_claims")
        with subprocess.Popen(["unzip", "-p", str(raw_zip)], stdout=subprocess.PIPE) as p_uz:
            subprocess.run([str(bin_path), str(pids_txt), str(claims_tsv)], stdin=p_uz.stdout, check=True)
            p_uz.stdout.close()

        df_cl = pd.read_csv(
            claims_tsv,
            sep="\t",
            quoting=csv.QUOTE_NONE,
            dtype={"patent_id": str, "claim_no": int, "ind_flg": int, "claim_txt": str},
        )

    df_cl.to_parquet(cache_path, index=False)
    logger.info(
        f"Cached {len(df_cl):,} claim rows across {df_cl['patent_id'].nunique():,} patents "
        f"in {time.time() - t0:.2f}s."
    )
    return df_cl


def _count_syllables(word: str) -> int:
    """Fast heuristic English syllable counter matching standard readability tools."""
    w = word.lower()
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    if w.startswith("y"):
        w = w[1:]
    return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))


def _clean_pdf_text(pdf_path: Path) -> str:
    """Extracts PDF text and repairs kerning letter-splits and line-break hyphens."""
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
            s = re.sub(r"\bs\s+aid\b", "said", s)
            s = re.sub(r"\bt\s+he\b", "the", s)
            s = re.sub(r"\bc\s+hemical\b", "chemical", s)
            lines.append(s)
        pages_txt.append("\n".join(lines))
    full = "\n".join(pages_txt)
    return re.sub(r"[\-\u2010]\s*\n\s*", "-", full)


def extract_eligibility_reference_claims(
    sample_pdf_path: Path,
    guidance_pdf_path: Path,
    logger: logging.Logger,
) -> Tuple[List[str], List[str]]:
    """
    Parses the USPTO July 2015 Appendix 1 & Subject Matter Eligibility Guidance PDFs
    to extract sample claims categorized under:
      - Fundamental Economic Practices (`economic`)
      - An Idea 'of Itself' (`idea`)
    """
    logger.info("Parsing USPTO Eligibility PDFs for reference sample claims...")
    t1 = _clean_pdf_text(sample_pdf_path)
    t2 = _clean_pdf_text(guidance_pdf_path)

    def _between(txt: str, start_pat: str, end_pat: str) -> str:
        m = re.search(f"(?:{start_pat})(.*?)(?:{end_pat})", txt, re.S)
        return m.group(1).strip() if (m and m.group(1) is not None) else ""

    # Category 1: Fundamental Economic Practices (Alice, Bilski, Dealertrack, buySAFE, Ultramercial)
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

    # Category 2: An Idea 'of Itself' (Examples 21 & 22, SmartGene, Cyberfone, Digitech)
    ex21 = _between(t1, r"21\. Transmission Of Stock Quote Data", r"22\. Graphical User Interface")
    ex22 = _between(t1, r"22\. Graphical User Interface For Meal Planning", r"23\. Graphical User Interface")
    idea_named = {
        "Ex21_Claim1": _between(ex21, r"Claims\s*\n\s*1\.", r"\n2\. A method of distributing"),
        "Ex21_Claim2": "A method of distributing " + _between(ex21, r"2\. A method of distributing", r"\nAnalysis"),
        "Ex22_Claim2": _between(ex22, r"Claim\s*\n\s*2\.", r"\nAnalysis"),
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
        "Digitech_Claim10": _between(
            _between(t2, r"1\. Digitech Image Tech\.", r"The court found"),
            r"Claim 10\.",
            r"$",
        ),
    }

    for k, v in {**econ_named, **idea_named}.items():
        assert len(v) > 50, f"Failed to parse reference claim '{k}' from eligibility PDFs!"

    logger.info(
        f"  Extracted {len(econ_named)} Economic sample claims and {len(idea_named)} Idea sample claims cleanly."
    )
    return list(econ_named.values()), list(idea_named.values())


def compute_claim_text_indicators(
    df_cohort: pd.DataFrame,
    asset_dir: Path,
    doc_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 2: Claim-Text Indicators (Readability, Length, Abstractness)")
    logger.info("=" * 75)

    df_cl = ensure_claims_cache(df_cohort, asset_dir, interim_dir, overwrite_cache, logger)
    coh_pids = set(df_cohort["patent_id"].astype(str))
    df_cl = df_cl[df_cl["patent_id"].astype(str).isin(coh_pids)].copy()
    df_cl = df_cl.sort_values(["patent_id", "claim_no"]).reset_index(drop=True)

    # Strip leading claim numbers ('1. ', '2. ', ...)
    df_cl["claim_clean"] = df_cl["claim_txt"].fillna("").str.replace(r"^\s*\d+\.\s*", "", regex=True)

    # 1. Abstractness via pairwise TF-IDF cosine similarity over individual claims
    t0 = time.time()
    econ_samples, idea_samples = extract_eligibility_reference_claims(
        asset_dir / "sample-claims-july-2015.pdf",
        doc_dir / "July 2015 Update on Subject Matter Eligibility.pdf",
        logger,
    )
    claim_texts = df_cl["claim_clean"].tolist()
    logger.info(f"Fitting TfidfVectorizer across {len(claim_texts):,} individual cohort claims...")
    vec = TfidfVectorizer(stop_words="english", lowercase=True, min_df=2, dtype=np.float32)
    X_claims = vec.fit_transform(claim_texts)
    X_econ = vec.transform(econ_samples)
    X_idea = vec.transform(idea_samples)

    sim_econ = (X_claims @ X_econ.T).toarray().max(axis=1)
    sim_idea = (X_claims @ X_idea.T).toarray().max(axis=1)
    df_cl["sim_econ"] = sim_econ.astype(np.float64)
    df_cl["sim_idea"] = sim_idea.astype(np.float64)
    abs_agg = (
        df_cl.groupby("patent_id")[["sim_econ", "sim_idea"]]
        .max()
        .reset_index()
        .rename(columns={"sim_econ": "lai_abstractness_economic", "sim_idea": "lai_abstractness_idea"})
    )
    logger.info(f"Computed TF-IDF abstractness scores in {time.time() - t0:.2f}s.")

    # 2. Word count, SMOG, Coleman-Liau per patent
    t1 = time.time()
    logger.info("Computing Readability-SMOG, Readability-CLIndex, and Claim Length...")
    sent_pat = re.compile(r"(?<!e\.g)(?<!i\.e)(?<!U\.S)[.!?]+(?:\s|$)")
    word_pat = re.compile(r"[A-Za-z]+")

    df_cl["n_words_ws"] = df_cl["claim_clean"].str.split().str.len()
    df_cl["n_sents"] = df_cl["claim_clean"].apply(lambda s: max(1, len(sent_pat.findall(s))))

    # Cache word syllable check across vocabulary for massive speedup (~5x faster than regex per token)
    syl_cache: Dict[str, int] = {}

    pids_out = []
    claim_len_out = []
    smog_out = []
    cli_out = []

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
                if len(syl_cache) < 250000:
                    syl_cache[tok] = cnt
            if cnt >= 3:
                polysyl += 1

        smog = 1.0430 * math.sqrt(polysyl * (30.0 / max(1, total_sents))) + 3.1291
        L = (letters / n_alpha) * 100.0
        S = (total_sents / n_alpha) * 100.0
        clindex = 0.0588 * L - 0.296 * S - 15.8

        pids_out.append(pid)
        claim_len_out.append(total_words_ws)
        smog_out.append(smog)
        cli_out.append(clindex)
        start = end

    read_df = pd.DataFrame({
        "patent_id": pids_out,
        "lai_readability_smog": smog_out,
        "lai_readability_clindex": cli_out,
        "lai_claim_length": claim_len_out,
    })
    out_df = read_df.merge(abs_agg, on="patent_id", how="inner")
    logger.info(f"Computed readability & claim lengths for {len(out_df):,} patents in {time.time() - t1:.2f}s.")
    return out_df


# -----------------------------------------------------------------------------
# Phase 3: Examination-Based Indicator (lai_log_duration — Dynamic)
# -----------------------------------------------------------------------------
def compute_examination_log_duration(
    df_cohort: pd.DataFrame,
    cutoff_days: int,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 3: Examination Transaction Log Duration (lai_log_duration)")
    logger.info("=" * 75)

    app_cache = interim_dir / "filtered_cohort_app_numbers.parquet"
    tx_cache = interim_dir / "filtered_transactions.parquet"
    coh_pids = set(df_cohort["patent_id"].astype(str))

    if app_cache.exists() and not overwrite_cache:
        logger.info(f"Loading cached PatEx application mapping from {app_cache}...")
        df_app = pq.read_table(app_cache).to_pandas()
    else:
        app_zip = asset_dir / "application_data.csv.zip"
        assert app_zip.exists(), f"Missing {app_zip}"
        logger.info(f"Streaming {app_zip} to map patent_number -> application_number...")
        rows = []
        with zipfile.ZipFile(app_zip) as z:
            with z.open(z.namelist()[0]) as f:
                for ch in pd.read_csv(
                    f, usecols=["application_number", "patent_number", "filing_date"], chunksize=500_000, dtype=str
                ):
                    ch["patent_id"] = ch["patent_number"].fillna("").str.strip().str.lstrip("0")
                    sub = ch[ch["patent_id"].isin(coh_pids)][["patent_id", "application_number", "filing_date"]]
                    if len(sub):
                        rows.append(sub)
        df_app = pd.concat(rows, ignore_index=True).drop_duplicates(subset=["patent_id"])
        df_app.to_parquet(app_cache, index=False)

    logger.info(
        f"PatEx application_number match rate: {len(df_app):,} / {len(coh_pids):,} "
        f"({len(df_app)/len(coh_pids)*100:.2f}%)"
    )

    if tx_cache.exists() and not overwrite_cache:
        logger.info(f"Loading cached PatEx transactions from {tx_cache}...")
        df_tx = pq.read_table(tx_cache).to_pandas()
    else:
        tx_zip = asset_dir / "transactions.csv.zip"
        assert tx_zip.exists(), f"Missing {tx_zip}"
        t0 = time.time()
        logger.info(f"Streaming {tx_zip} via C++ filter...")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            apps_txt = tmp / "coh_apps.txt"
            tx_csv = tmp / "filtered_tx.csv"
            df_app["application_number"].dropna().astype(str).str.strip().drop_duplicates().to_csv(
                apps_txt, index=False, header=False
            )
            bin_path = compile_cpp_helper(EXTRACT_TX_CPP, tmp / "extract_tx")
            with subprocess.Popen(["unzip", "-p", str(tx_zip)], stdout=subprocess.PIPE) as p_uz:
                subprocess.run([str(bin_path), str(apps_txt), str(tx_csv)], stdin=p_uz.stdout, check=True)
                p_uz.stdout.close()
            df_tx = pd.read_csv(tx_csv, dtype=str)
        df_tx.to_parquet(tx_cache, index=False)
        logger.info(f"Cached {len(df_tx):,} cohort transaction records in {time.time() - t0:.2f}s.")

    # Exclude maintenance/expiration outcome event codes (M*/F*/EXP*) and cap the
    # transaction observation horizon at 9.0 years post-grant so Stage 3 outcome codes
    # (e.g. M1553) and the 2023-06-09 PatEx archive ceiling cannot leak or censor by grant year.
    tx_cutoff_days = min(cutoff_days, int(round(9.0 * 365.25)))
    m = df_cohort[["patent_id", "patent_date"]].merge(
        df_app[["patent_id", "application_number"]], on="patent_id", how="inner"
    )
    m["cutoff"] = pd.to_datetime(m["patent_date"]) + pd.to_timedelta(tx_cutoff_days, unit="D")

    ec = df_tx["event_code"].fillna("").astype(str).str.strip().str.upper()
    df_tx_clean = df_tx[~ec.str.match(r"^(M\d+|F\d+|EXP)")].copy()
    df_tx_clean["rdate"] = pd.to_datetime(df_tx_clean["recorded_date"], errors="coerce")
    tx_m = df_tx_clean.merge(
        m[["application_number", "patent_id", "cutoff"]], on="application_number", how="inner"
    )
    tx_m = tx_m[tx_m["rdate"].notna() & (tx_m["rdate"] <= tx_m["cutoff"])]

    agg = tx_m.groupby("patent_id")["rdate"].agg(["min", "max"]).reset_index()
    agg["dur_days"] = (agg["max"] - agg["min"]).dt.days.clip(lower=0)
    agg["lai_log_duration"] = np.log1p(agg["dur_days"])
    logger.info(
        f"Computed leak-free lai_log_duration (non-maint events <= {tx_cutoff_days}d) "
        f"for {len(agg):,} / {len(df_cohort):,} patents "
        f"(mean={agg['lai_log_duration'].mean():.4f}, median={agg['lai_log_duration'].median():.4f})."
    )
    return agg[["patent_id", "lai_log_duration"]]


# -----------------------------------------------------------------------------
# Phase 4: Lai Baseline Citation & CPC Indicators
# -----------------------------------------------------------------------------
def compute_lai_citation_baselines(
    df_cohort: pd.DataFrame,
    cutoff_days: int,
    asset_dir: Path,
    interim_dir: Path,
    overwrite_cache: bool,
    logger: logging.Logger,
) -> pd.DataFrame:
    logger.info("=" * 75)
    logger.info("PHASE 4: Lai et al. CPC Originality/Generality, Cycle Time, Forward Citations")
    logger.info("=" * 75)

    us_path = interim_dir / "filtered_us_citations.parquet"
    assert us_path.exists(), f"Missing {us_path}"
    df_us = pq.read_table(us_path, columns=["patent_id", "citation_id", "citation_date"]).to_pandas()
    df_us["patent_id"] = df_us["patent_id"].astype(str)
    df_us["citation_id"] = df_us["citation_id"].astype(str)

    coh_pids = set(df_cohort["patent_id"].astype(str))
    patent_date_map = dict(zip(df_cohort["patent_id"].astype(str), df_cohort["patent_date"].astype(str)))

    bwd_df = (
        df_us[df_us["patent_id"].isin(coh_pids)]
        .drop_duplicates(subset=["patent_id", "citation_id"])
        .copy()
    )
    fwd_df = (
        df_us[df_us["citation_id"].isin(coh_pids)]
        .drop_duplicates(subset=["patent_id", "citation_id"])
        .copy()
    )
    needed_pids = set(bwd_df["citation_id"]) | set(fwd_df["patent_id"]) | coh_pids

    # Load or build primary 4-digit CPC subclass map
    cpc_cache = interim_dir / "filtered_citation_cpc.parquet"
    if cpc_cache.exists() and not overwrite_cache:
        logger.info(f"Loading cached primary CPC map from {cpc_cache}...")
        df_cpc_map = pq.read_table(cpc_cache).to_pandas()
        primary_cpc = dict(zip(df_cpc_map["patent_id"].astype(str), df_cpc_map["cpc_subclass"].astype(str)))
    else:
        g_cpc_zip = asset_dir / "g_cpc_current.tsv.zip"
        assert g_cpc_zip.exists(), f"Missing {g_cpc_zip}"
        logger.info(f"Streaming {g_cpc_zip} for {len(needed_pids):,} patents' primary CPC subclasses...")
        primary_cpc: Dict[str, str] = {}
        with zipfile.ZipFile(g_cpc_zip) as z:
            with z.open(z.namelist()[0]) as f:
                for ch in pd.read_csv(
                    f, sep="\t", usecols=["patent_id", "cpc_sequence", "cpc_subclass"], chunksize=2_000_000, dtype=str
                ):
                    sub = ch[ch["patent_id"].isin(needed_pids)]
                    for pid, seq, subcls in zip(sub["patent_id"], sub["cpc_sequence"], sub["cpc_subclass"]):
                        if pd.isna(subcls):
                            continue
                        if pid not in primary_cpc or seq == "0":
                            primary_cpc[pid] = subcls
        pd.DataFrame(list(primary_cpc.items()), columns=["patent_id", "cpc_subclass"]).to_parquet(
            cpc_cache, index=False
        )

    logger.info(f"Primary CPC coverage on cited/citing universe: {len(primary_cpc):,} / {len(needed_pids):,}")

    # Load or build citing patent grant dates map
    citing_date_cache = interim_dir / "filtered_citing_grant_dates.parquet"
    citing_pids = set(fwd_df["patent_id"])
    if citing_date_cache.exists() and not overwrite_cache:
        logger.info(f"Loading cached forward-citing grant dates from {citing_date_cache}...")
        df_cd = pq.read_table(citing_date_cache).to_pandas()
        citing_dates = dict(zip(df_cd["patent_id"].astype(str), df_cd["citing_date"].astype(str)))
    else:
        g_pat_zip = asset_dir / "g_patent.tsv.zip"
        assert g_pat_zip.exists(), f"Missing {g_pat_zip}"
        logger.info(f"Streaming {g_pat_zip} for {len(citing_pids):,} citing patent grant dates...")
        citing_dates: Dict[str, str] = {}
        with zipfile.ZipFile(g_pat_zip) as z:
            with z.open(z.namelist()[0]) as f:
                for ch in pd.read_csv(
                    f, sep="\t", usecols=["patent_id", "patent_date"], chunksize=1_000_000, dtype=str
                ):
                    sub = ch[ch["patent_id"].isin(citing_pids)]
                    for pid, pdate in zip(sub["patent_id"], sub["patent_date"]):
                        citing_dates[pid] = pdate
        pd.DataFrame(list(citing_dates.items()), columns=["patent_id", "citing_date"]).to_parquet(
            citing_date_cache, index=False
        )

    # 1. Backward Citations: lai_originality_cpc & lai_tech_cycle_time (in days)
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
        bwd_records.append((pid, round(orig_cpc, 6), round(cycle_days, 2)))

    df_bwd_feat = pd.DataFrame(
        bwd_records, columns=["patent_id", "lai_originality_cpc", "lai_tech_cycle_time"]
    )

    # 2. Forward Citations up to cutoff: lai_generality_cpc & lai_forward_citations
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
        fwd_records.append((focal_pid, round(gen_cpc, 6), len(c_list)))

    df_fwd_feat = pd.DataFrame(
        fwd_records, columns=["patent_id", "lai_generality_cpc", "lai_forward_citations"]
    )

    res = df_cohort[["patent_id"]].merge(df_bwd_feat, on="patent_id", how="left").merge(
        df_fwd_feat, on="patent_id", how="left"
    )
    res["lai_originality_cpc"] = res["lai_originality_cpc"].fillna(0.0).astype(float)
    res["lai_tech_cycle_time"] = res["lai_tech_cycle_time"].fillna(0.0).astype(float)
    res["lai_generality_cpc"] = res["lai_generality_cpc"].fillna(0.0).astype(float)
    res["lai_forward_citations"] = res["lai_forward_citations"].fillna(0).astype(int)
    logger.info("Completed Lai baseline citation/CPC features.")
    return res


# -----------------------------------------------------------------------------
# Main Pipeline Execution
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Engineer 12 Lai et al. (2026) patent value indicators without modifying Lin (2015) files."
    )
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3], help="Maintenance decision stage (default: 3).")
    parser.add_argument("--cutoff-years", type=float, default=None, help="Optional float years override for dynamic cutoff.")
    parser.add_argument("--lin-file", type=Path, default=Path("data/processed/lin_2015_features.parquet"))
    parser.add_argument("--cohort-file", type=Path, default=Path("data/interim/cohort_patents.parquet"))
    parser.add_argument("--asset-dir", type=Path, default=Path("asset"))
    parser.add_argument("--doc-dir", type=Path, default=Path("doc"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--output-file", type=Path, default=Path("data/processed/lin_plus_lai_features.parquet"))
    parser.add_argument("--overwrite-cache", action="store_true", help="Re-extract cached intermediate Parquet tables.")

    args = parser.parse_args()
    logger = setup_logger()
    t_start = time.time()

    cutoff_years = args.cutoff_years if args.cutoff_years is not None else STAGE_CUTOFF_YEARS[args.stage]
    cutoff_days = int(round(cutoff_years * 365.25))

    logger.info("=" * 80)
    logger.info("LAI, WEI, & HWANG (2026) 12-INDICATOR FEATURE ENGINEERING PIPELINE")
    logger.info(f"Target Stage: Stage {args.stage} | Dynamic Cutoff Horizon: {cutoff_years:.2f} years ({cutoff_days} days)")
    logger.info("=" * 80)

    assert args.lin_file.exists(), f"Missing baseline feature file: {args.lin_file}"
    assert args.cohort_file.exists(), f"Missing cohort metadata file: {args.cohort_file}"

    df_lin = pq.read_table(args.lin_file).to_pandas()
    df_lin["patent_id"] = df_lin["patent_id"].astype(str)
    df_cohort = pq.read_table(args.cohort_file, columns=["patent_id", "patent_date"]).to_pandas()
    df_cohort["patent_id"] = df_cohort["patent_id"].astype(str)
    logger.info(f"Loaded intact Lin (2015) dataset: {df_lin.shape} | Cohort metadata: {len(df_cohort):,} patents")

    # Ensure strictly aligned cohort order
    df_base = df_lin[["patent_id"]].merge(df_cohort, on="patent_id", how="left")
    assert df_base["patent_date"].notna().all(), "Missing patent_date for some patents in lin_2015_features!"

    # Execute all 4 indicator phases
    df_net = compute_citation_network_indicators(
        df_base, cutoff_days, args.stage, args.asset_dir, args.interim_dir, args.overwrite_cache, logger
    )
    df_text = compute_claim_text_indicators(
        df_base, args.asset_dir, args.doc_dir, args.interim_dir, args.overwrite_cache, logger
    )
    df_dur = compute_examination_log_duration(
        df_base, cutoff_days, args.asset_dir, args.interim_dir, args.overwrite_cache, logger
    )
    df_cit = compute_lai_citation_baselines(
        df_base, cutoff_days, args.asset_dir, args.interim_dir, args.overwrite_cache, logger
    )

    # Merge all 12 Lai features onto intact Lin (2015) dataset
    df_merged = (
        df_lin.merge(df_net[["patent_id", "lai_spnp", "lai_cd"]], on="patent_id", how="left")
        .merge(
            df_text[
                [
                    "patent_id",
                    "lai_readability_smog",
                    "lai_readability_clindex",
                    "lai_abstractness_economic",
                    "lai_abstractness_idea",
                    "lai_claim_length",
                ]
            ],
            on="patent_id",
            how="left",
        )
        .merge(df_dur[["patent_id", "lai_log_duration"]], on="patent_id", how="left")
        .merge(
            df_cit[
                [
                    "patent_id",
                    "lai_originality_cpc",
                    "lai_generality_cpc",
                    "lai_tech_cycle_time",
                    "lai_forward_citations",
                ]
            ],
            on="patent_id",
            how="left",
        )
    )

    lai_cols = [
        "lai_spnp",
        "lai_cd",
        "lai_readability_smog",
        "lai_readability_clindex",
        "lai_abstractness_economic",
        "lai_abstractness_idea",
        "lai_log_duration",
        "lai_originality_cpc",
        "lai_generality_cpc",
        "lai_tech_cycle_time",
        "lai_claim_length",
        "lai_forward_citations",
    ]
    for col in lai_cols:
        assert col in df_merged.columns, f"Missing expected output column: {col}"

    assert len(df_merged) == len(df_lin), f"Row count mismatch after merge: {len(df_merged)} vs {len(df_lin)}"
    assert len(df_merged.columns) == 40, f"Expected 40 columns (5 meta + 23 Lin + 12 Lai), got {len(df_merged.columns)}"

    # Save combined 35-feature dataset without modifying lin_2015_features.parquet
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df_merged, preserve_index=False), args.output_file, compression="snappy")
    logger.info(
        f"Saved combined 35-feature dataset to {args.output_file}: shape={df_merged.shape} "
        f"({args.output_file.stat().st_size / (1024**2):.2f} MB)"
    )

    # Print descriptive sanity-check statistics (Tables A3-1 to A3-4 comparison)
    eval_df = df_merged[~df_merged["is_baseline_2010"]]
    for label, sub_df in [("EVALUATION COHORT (2011-2013, N=40,381)", eval_df), ("FULL COHORT (2010-2013, N=55,428)", df_merged)]:
        print("\n" + "=" * 90)
        print(f"DESCRIPTIVE STATISTICS: 12 LAI ET AL. (2026) INDICATORS — {label}")
        print("=" * 90)
        print(f"{'Feature Name':<28} | {'Mean':>10} | {'S.D.':>10} | {'Min':>10} | {'Max':>12} | {'Missing %':>9}")
        print("-" * 90)
        for col in lai_cols:
            s = sub_df[col]
            miss_pct = s.isna().mean() * 100.0
            print(
                f"{col:<28} | {s.mean():>10.4f} | {s.std():>10.4f} | {s.min():>10.4f} | "
                f"{s.max():>12.4f} | {miss_pct:>8.3f}%"
            )
        print("=" * 90)

    logger.info(f"Pipeline completed successfully in {time.time() - t_start:.2f} seconds.")


if __name__ == "__main__":
    main()

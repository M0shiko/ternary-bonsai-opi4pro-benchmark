## Headline (Bonsai 2, PQ2_0)
model  params  S_GB   bpw  r_gen  r_gen_ci  r_gen_threads  r_pp512  r_pp512_ci  r_pp_threads  n_reps  eff_GBps    ppl  ppl_ci95   bpb  hs_acc  hs_lo  hs_hi  hs_n  ctx_depth_max  ctx_retained_pct  turn_500_200_s
   2B   1.882 0.506 2.152 12.304     0.016              2   41.694       0.363             8       5     6.229 21.411     1.336 1.086  46.333 40.773 51.987   300           4096            87.321          28.248
   4B   4.206 1.135 2.160  5.332     0.006              2   15.675       0.106             8       5     6.055 15.295     0.918 0.967  61.667 56.050 66.988   300           4096            85.397          69.405
   9B   8.954 2.406 2.150  3.174     0.006              2    8.177       0.044             8       5     7.635 15.174     0.930 0.964  67.667 62.179 72.707   300           4096            90.974         124.165
  27B  26.896 7.195 2.140  1.006     0.001              2    2.217       0.021             6       3     7.241  7.984     0.399 0.736  71.000 61.461 78.985   100           2048            96.692         424.296

## Bandwidth law: B = 6.758 GB/s, 95% CI [5.645, 8.090], R2 = 0.9776, CV of S*r = 11.3 %, max |residual| = 13.0 %
   B / copy-1t = 61 %, B / copy-8t = 84 %  (copy 1t 10.99, 8t 8.00 GB/s)

## KV-cache traffic model (flash attention off): per-token time t(d) = t0 + a*d
  family model  attn_layers  kv_heads  head_dim  kv_KiB_per_token  kv_MB_at_D    D  S_GB  slope_ms_per_1k  slope_ci_ms_per_1k  pred_slope_ms_per_1k  meas_over_pred  lin_R2  retained_meas_pct  retained_pred_pct
Bonsai 2    2B            6         2       256              12.0      50.332 4096 0.506            2.962               0.137                 2.008           1.475   0.999             87.321             90.958
Bonsai 2    4B            8         4       256              32.0     134.218 4096 1.135            7.777               0.798                 5.403           1.439   0.997             85.397             89.429
Bonsai 2    9B            8         4       256              32.0     134.218 4096 2.406            7.837               0.710                 4.393           1.784   0.998             90.974             94.716
Bonsai 2   27B           16         4       256              64.0     134.218 2048 7.195           16.725               1.686                 9.031           1.852   0.999             96.692             98.169
Bonsai 1  1.7B           28         8       128             112.0     469.762 4096 0.457           21.485               1.312                18.497           1.162   0.999             45.990             49.311
Bonsai 1    4B           36         8       128             144.0     603.980 4096 1.069           48.420               3.719                20.748           2.334   0.998             44.052             63.898
Bonsai 1    8B           36         8       128             144.0     603.980 4096 2.176           45.804               2.058                18.890           2.425   0.999             60.031             78.274

crossing Bonsai 1 1.7B / Bonsai 2 2B: d* = 488 tokens
crossing Bonsai 1 4B / Bonsai 2 4B: d* = 906 tokens
crossing Bonsai 1 8B / Bonsai 2 9B: d* = 1153 tokens

## Paired tests
                 comparison                                 test   n  acc_a  acc_b  diff_pts  only_a_right  only_b_right         p    p_holm  holm_threshold_0.05
           Bonsai 2 2B → 4B           HellaSwag (McNemar, exact) 300  46.33  61.67     15.33             6            52 3.158e-10 3.158e-09                0.005
           Bonsai 2 4B → 9B           HellaSwag (McNemar, exact) 300  61.67  67.67         6             9            27  0.003933   0.03147              0.00625
          Bonsai 2 9B → 27B           HellaSwag (McNemar, exact) 100     66     71         5             4             9    0.2668         1             0.008333
Bonsai 1 1.7B → Bonsai 2 2B           HellaSwag (McNemar, exact) 300     49  46.33    -2.667            30            22    0.3317         1                 0.01
  Bonsai 1 4B → Bonsai 2 4B           HellaSwag (McNemar, exact) 300  60.33  61.67     1.333            17            21    0.6271         1               0.0125
  Bonsai 1 8B → Bonsai 2 9B           HellaSwag (McNemar, exact) 300     68  67.67   -0.3333            20            19         1         1                 0.05
                    4B → 9B WikiText-2 NLL per window (paired t)  40   15.3  15.17   -0.7924           NaN           NaN    0.7048         1              0.01667
                    2B → 4B WikiText-2 NLL per window (paired t)  40  21.41   15.3    -28.56           NaN           NaN 7.777e-21 1.089e-19             0.003571
                   9B → 27B WikiText-2 NLL per window (paired t)  40  15.17  7.984    -47.38           NaN           NaN 5.332e-32 7.997e-31             0.003333
       PQ2_0 2B → PTQ1_0 2B WikiText-2 NLL per window (paired t)  40  21.41  21.39  -0.08407           NaN           NaN  0.007903   0.05532             0.007143
       PQ2_0 4B → PTQ1_0 4B WikiText-2 NLL per window (paired t)  40   15.3   15.3 0.0006538           NaN           NaN    0.9875         1                0.025
Bonsai 1 1.7B → Bonsai 2 2B       best generation rate (Welch t)  10  14.24   12.3     -13.6           NaN           NaN  1.51e-15 1.812e-14             0.004167
  Bonsai 1 4B → Bonsai 2 4B       best generation rate (Welch t)  10   6.68  5.332    -20.17           NaN           NaN 1.762e-17  2.29e-16             0.003846
  Bonsai 1 8B → Bonsai 2 9B       best generation rate (Welch t)  10   3.76  3.174    -15.59           NaN           NaN 1.263e-10 1.389e-09             0.004545
Bonsai 1 27B → Bonsai 2 27B       best generation rate (Welch t)   6   0.96  1.006     4.833           NaN           NaN 1.271e-05 0.0001144             0.005556

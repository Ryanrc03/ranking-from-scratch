
## 原始 CSV（data/raw/data）

- `log_random_4_22_to_5_08_1k.csv` 3 MB, 19 cols: user_id, video_id, date, hourmin, time_ms, is_click, is_like, is_follow, is_comment, is_forward, is_hate, long_view, play_time_ms, duration_ms, profile_stay_time, comment_stay_time, is_profile_enter, is_rand, tab
  first row: 0,5543,20220430,1800,1651314030792,0,0,0,0,0,0,0,863,30066,0,0,0,1,1
- `log_standard_4_08_to_4_21_1k.csv` 374 MB, 19 cols: user_id, video_id, date, hourmin, time_ms, is_click, is_like, is_follow, is_comment, is_forward, is_hate, long_view, play_time_ms, duration_ms, profile_stay_time, comment_stay_time, is_profile_enter, is_rand, tab
  first row: 0,4354972,20220409,900,1649467982289,0,0,0,0,0,0,0,0,70100,0,0,0,0,0
- `log_standard_4_22_to_5_08_1k.csv` 492 MB, 19 cols: user_id, video_id, date, hourmin, time_ms, is_click, is_like, is_follow, is_comment, is_forward, is_hate, long_view, play_time_ms, duration_ms, profile_stay_time, comment_stay_time, is_profile_enter, is_rand, tab
  first row: 0,554434,20220422,500,1650575715200,0,0,0,0,0,0,0,3925,7833,0,0,1,0,1
- `user_features_1k.csv` 0 MB, 31 cols: user_id, user_active_degree, is_lowactive_period, is_live_streamer, is_video_author, follow_user_num, follow_user_num_range, fans_user_num, fans_user_num_range, friend_user_num, friend_user_num_range, register_days, register_days_range, onehot_feat0, onehot_feat1, onehot_feat2, onehot_feat3, onehot_feat4, onehot_feat5, onehot_feat6, onehot_feat7, onehot_feat8, onehot_feat9, onehot_feat10, onehot_feat11, onehot_feat12, onehot_feat13, onehot_feat14, onehot_feat15, onehot_feat16, onehot_feat17
  first row: 0,full_active,0,1,1,514,500+,150,"[100,1k)",34,"[30,60)",799,730+,1,1,29,949,1.0,0,0,14,135,6,3,0,0.0,1.0,0.0,0.0,0.0,0.0
- `video_features_basic_1k.csv` 377 MB, 12 cols: video_id, author_id, video_type, upload_dt, upload_type, visible_status, video_duration, server_width, server_height, music_id, music_type, tag
  first row: 0,7349781,NORMAL,2022-04-10,LongImport,0.0,87433.0,720.0,1280.0,9155697141,9.0,39
- `video_features_statistic_1k.csv` 3,371 MB, 52 cols: video_id, counts, show_cnt, show_user_num, play_cnt, play_user_num, play_duration, complete_play_cnt, complete_play_user_num, valid_play_cnt, valid_play_user_num, long_time_play_cnt, long_time_play_user_num, short_time_play_cnt, short_time_play_user_num, play_progress, comment_stay_duration, like_cnt, like_user_num, click_like_cnt, double_click_cnt, cancel_like_cnt, cancel_like_user_num, comment_cnt, comment_user_num, direct_comment_cnt, reply_comment_cnt, delete_comment_cnt, delete_comment_user_num, comment_like_cnt, comment_like_user_num, follow_cnt, follow_user_num, cancel_follow_cnt, cancel_follow_user_num, share_cnt, share_user_num, download_cnt, download_user_num, report_cnt, report_user_num, reduce_similar_cnt, reduce_similar_user_num, collect_cnt, collect_user_num, cancel_collect_cnt, cancel_collect_user_num, direct_comment_user_num, reply_comment_user_num, share_all_cnt, share_all_user_num, outsite_share_all_cnt
  first row: 0,102,2579.686274509804,2308.323529411765,816.8823529411765,713.1764705882352,27679151.656862747,195.2549019607843,183.09803921568627,443.0196078431373,414.4313

## 1. log.parquet：一行 = 一次曝光（standard + random 合并、去重、按时间排序）

`log.parquet`: 11,661,848 rows x 22 cols, 186 MB on disk

| column | c0      | c1      | c2    | c3      | c4      | c5      | c6      | c7      | c8      | c9      | c10     | c11     | c12     | c13     | c14     | c15     | c16     | c17    | c18  | c19   | c20    | c21    |
| ---    | ---     | ---     | ---   | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---     | ---    | ---  | ---   | ---    | ---    |
| str    | str     | str     | str   | str     | str     | str     | str     | str     | str     | str     | str     | str     | str     | str     | str     | str     | str     | str    | str  | str   | str    | str    |
|--------|---------|---------|-------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|--------|------|-------|--------|--------|
| column | user_id | video_i | date  | hourmin | time_ms | is_clic | is_like | is_foll | is_comm | is_forw | is_hate | long_vi | play_ti | duratio | profile | comment | is_prof | is_ran | tab  | split | row_id | ts     |
|        |         | d       |       |         |         | k       |         | ow      | ent     | ard     |         | ew      | me_ms   | n_ms    | _stay_t | _stay_t | ile_ent | d      |      |       |        |        |
|        |         |         |       |         |         |         |         |         |         |         |         |         |         |         | ime     | ime     | er      |        |      |       |        |        |
| dtype  | UInt32  | UInt32  | Int32 | Int16   | Int64   | Int8    | Int8    | Int8    | Int8    | Int8    | Int8    | Int8    | Int64   | Int64   | Int64   | Int64   | Int8    | Int8   | Int8 | UInt8 | UInt32 | Dateti |
|        |         |         |       |         |         |         |         |         |         |         |         |         |         |         |         |         |         |        |      |       |        | me(tim |
|        |         |         |       |         |         |         |         |         |         |         |         |         |         |         |         |         |         |        |      |       |        | e_unit |
|        |         |         |       |         |         |         |         |         |         |         |         |         |         |         |         |         |         |        |      |       |        | ='ms', |
|        |         |         |       |         |         |         |         |         |         |         |         |         |         |         |         |         |         |        |      |       |        | time_z |
|        |         |         |       |         |         |         |         |         |         |         |         |         |         |         |         |         |         |        |      |       |        | one=No |
|        |         |         |       |         |         |         |         |         |         |         |         |         |         |         |         |         |         |        |      |       |        | ne)    |

| row_id | user_id | video_id | ts                      | tab | split | is_click | long_view | is_like | play_time_ms | duration_ms | is_rand |
| ---    | ---     | ---      | ---                     | --- | ---   | ---      | ---       | ---     | ---          | ---         | ---     |
| u32    | u32     | u32      | datetime[ms]            | i8  | u8    | i8       | i8        | i8      | i64          | i64         | i8      |
|--------|---------|----------|-------------------------|-----|-------|----------|-----------|---------|--------------|-------------|---------|
| 0      | 867     | 352220   | 2022-04-07 14:00:03.236 | 0   | 0     | 0        | 0         | 0       | 0            | 73966       | 0       |
| 1      | 867     | 548972   | 2022-04-07 14:00:03.236 | 0   | 0     | 1        | 1         | 0       | 65647        | 65366       | 0       |
| 2      | 867     | 770494   | 2022-04-07 14:00:03.236 | 0   | 0     | 0        | 0         | 0       | 0            | 50601       | 0       |
| 3      | 867     | 993205   | 2022-04-07 14:00:03.236 | 0   | 0     | 1        | 0         | 0       | 14155        | 127000      | 0       |

split 编码与行数：train=0 (5,021,422 行), valid=1 (2,503,287 行), test=2 (4,094,112 行), random=3 (43,027 行)


## 2. user.parquet：1,000 个用户的静态属性（类别已编码成整数，-1 = 缺失，is_live_streamer 2 = 未知）

`user.parquet`: 1,000 rows x 26 cols, 0 MB on disk

| column | c0     | c1     | c2    | c3    | c4    | c5    | c6    | c7    | c8    | c9    | c10   | c11   | c12   | c13   | c14   | c15   | c16   | c17   | c18   | c19   | c20   | c21   | c22   | c23   | c24   | c25   |
| ---    | ---    | ---    | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   |
| str    | str    | str    | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   | str   |
|--------|--------|--------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| column | user_i | user_a | is_li | is_vi | follo | fans_ | frien | regis | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho |
|        | d      | ctive_ | ve_st | deo_a | w_use | user_ | d_use | ter_d | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea |
|        |        | degree | reame | uthor | r_num | num   | r_num | ays   | t0    | t1    | t2    | t3    | t4    | t5    | t6    | t7    | t8    | t9    | t10   | t11   | t12   | t13   | t14   | t15   | t16   | t17   |
|        |        |        | r     |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |       |
| dtype  | UInt32 | UInt8  | UInt8 | UInt8 | Int32 | Int32 | Int32 | Int32 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 | Int16 |

| user_i | user_a | is_liv | is_vid | follow | fans_u | friend | regist | onehot | onehot | onehot | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho | oneho |
| d      | ctive_ | e_stre | eo_aut | _user_ | ser_nu | _user_ | er_day | _feat0 | _feat1 | _feat2 | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea | t_fea |
| ---    | degree | amer   | hor    | num    | m      | num    | s      | ---    | ---    | ---    | t3    | t4    | t5    | t6    | t7    | t8    | t9    | t10   | t11   | t12   | t13   | t14   | t15   | t16   | t17   |
| u32    | ---    | ---    | ---    | ---    | ---    | ---    | ---    | i16    | i16    | i16    | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   | ---   |
|        | u8     | u8     | u8     | i32    | i32    | i32    | i32    |        |        |        | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   | i16   |
|--------|--------|--------|--------|--------|--------|--------|--------|--------|--------|--------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| 0      | 0      | 1      | 1      | 514    | 150    | 34     | 799    | 1      | 1      | 29     | 949   | 1     | 0     | 0     | 14    | 135   | 6     | 3     | 0     | 0     | 1     | 0     | 0     | 0     | 0     |
| 1      | 0      | 2      | 1      | 457    | 20     | 3      | 1474   | 1      | 3      | 2      | 1160  | 4     | 0     | 0     | 31    | 283   | 6     | 2     | 2     | 1     | 0     | 1     | 0     | 0     | 0     |
| 2      | 0      | 2      | 1      | 8      | 26     | 3      | 231    | 1      | 0      | 2      | 1176  | 2     | 0     | 0     | 31    | 275   | 5     | 2     | 2     | 0     | 0     | 0     | 1     | 0     | 0     |


## 3. video.parquet：437 万视频的基础属性（upload_type 编码表在 video_vocab.json）

`video.parquet`: 4,371,868 rows x 11 cols, 52 MB on disk

| column | c0       | c1        | c2         | c3          | c4        | c5             | c6             | c7      | c8         | c9        | c10    |
| ---    | ---      | ---       | ---        | ---         | ---       | ---            | ---            | ---     | ---        | ---       | ---    |
| str    | str      | str       | str        | str         | str       | str            | str            | str     | str        | str       | str    |
|--------|----------|-----------|------------|-------------|-----------|----------------|----------------|---------|------------|-----------|--------|
| column | video_id | author_id | video_type | upload_type | upload_dt | visible_status | video_duration | aspect  | music_type | tag_first | n_tags |
| dtype  | UInt32   | UInt32    | UInt8      | UInt16      | Date      | Int8           | Float32        | Float32 | Int16      | Int16     | UInt8  |

| video_id | author_id | video_type | upload_type | upload_dt  | visible_status | video_duration | aspect   | music_type | tag_first | n_tags |
| ---      | ---       | ---        | ---         | ---        | ---            | ---            | ---      | ---        | ---       | ---    |
| u32      | u32       | u8         | u16         | date       | i8             | f32            | f32      | i16        | i16       | u8     |
|----------|-----------|------------|-------------|------------|----------------|----------------|----------|------------|-----------|--------|
| 0        | 7349781   | 0          | 0           | 2022-04-10 | 0              | 87433.0        | 1.777778 | 9          | 39        | 1      |
| 1        | 2103883   | 0          | 2           | 2022-04-10 | 0              | 218066.0       | 1.777778 | 9          | 2         | 1      |
| 2        | 5067285   | 0          | 1           | 2022-04-09 | 0              | 9233.0         | 1.777778 | 4          | 1         | 1      |


## 4. feat_*.parquet：滚动统计，每张表与 log.parquet 按 row_id 一一对齐

`feat_video.parquet`: 11,661,848 rows x 10 cols, 79 MB on disk

| column | c0     | c1         | c2             | c3          | c4         | c5             | c6          | c7          | c8              | c9           |
| ---    | ---    | ---        | ---            | ---         | ---        | ---            | ---         | ---         | ---             | ---          |
| str    | str    | str        | str            | str         | str        | str            | str         | str         | str             | str          |
|--------|--------|------------|----------------|-------------|------------|----------------|-------------|-------------|-----------------|--------------|
| column | row_id | video_n_1d | video_click_1d | video_lv_1d | video_n_7d | video_click_7d | video_lv_7d | video_n_all | video_click_all | video_lv_all |
| dtype  | UInt32 | Int32      | Int32          | Int32       | Int32      | Int32          | Int32       | Int32       | Int32           | Int32        |

| row_id | video_n_1d | video_click_1d | video_lv_1d | video_n_7d | video_click_7d | video_lv_7d | video_n_all | video_click_all | video_lv_all |
| ---    | ---        | ---            | ---         | ---        | ---            | ---         | ---         | ---             | ---          |
| u32    | i32        | i32            | i32         | i32        | i32            | i32         | i32         | i32             | i32          |
|--------|------------|----------------|-------------|------------|----------------|-------------|-------------|-----------------|--------------|
| 0      | 0          | 0              | 0           | 0          | 0              | 0           | 0           | 0               | 0            |
| 1      | 0          | 0              | 0           | 0          | 0              | 0           | 0           | 0               | 0            |
| 2      | 0          | 0              | 0           | 0          | 0              | 0           | 0           | 0               | 0            |

`feat_author.parquet`: 11,661,848 rows x 10 cols, 119 MB on disk

| column | c0     | c1          | c2              | c3           | c4          | c5              | c6           | c7           | c8               | c9            |
| ---    | ---    | ---         | ---             | ---          | ---         | ---             | ---          | ---          | ---              | ---           |
| str    | str    | str         | str             | str          | str         | str             | str          | str          | str              | str           |
|--------|--------|-------------|-----------------|--------------|-------------|-----------------|--------------|--------------|------------------|---------------|
| column | row_id | author_n_1d | author_click_1d | author_lv_1d | author_n_7d | author_click_7d | author_lv_7d | author_n_all | author_click_all | author_lv_all |
| dtype  | UInt32 | Int32       | Int32           | Int32        | Int32       | Int32           | Int32        | Int32        | Int32            | Int32         |

| row_id | author_n_1d | author_click_1d | author_lv_1d | author_n_7d | author_click_7d | author_lv_7d | author_n_all | author_click_all | author_lv_all |
| ---    | ---         | ---             | ---          | ---         | ---             | ---          | ---          | ---              | ---           |
| u32    | i32         | i32             | i32          | i32         | i32             | i32          | i32          | i32              | i32           |
|--------|-------------|-----------------|--------------|-------------|-----------------|--------------|--------------|------------------|---------------|
| 0      | 0           | 0               | 0            | 0           | 0               | 0            | 0            | 0                | 0             |
| 1      | 0           | 0               | 0            | 0           | 0               | 0            | 0            | 0                | 0             |
| 2      | 0           | 0               | 0            | 0           | 0               | 0            | 0            | 0                | 0             |

`feat_user.parquet`: 11,661,848 rows x 8 cols, 87 MB on disk

| column | c0     | c1        | c2            | c3         | c4        | c5            | c6         | c7         |
| ---    | ---    | ---       | ---           | ---        | ---       | ---           | ---        | ---        |
| str    | str    | str       | str           | str        | str       | str           | str        | str        |
|--------|--------|-----------|---------------|------------|-----------|---------------|------------|------------|
| column | row_id | user_n_1d | user_click_1d | user_lv_1d | user_n_7d | user_click_7d | user_lv_7d | user_gap_s |
| dtype  | UInt32 | Int32     | Int32         | Int32      | Int32     | Int32         | Int32      | Float32    |

| row_id | user_n_1d | user_click_1d | user_lv_1d | user_n_7d | user_click_7d | user_lv_7d | user_gap_s |
| ---    | ---       | ---           | ---        | ---       | ---           | ---        | ---        |
| u32    | i32       | i32           | i32        | i32       | i32           | i32        | f32        |
|--------|-----------|---------------|------------|-----------|---------------|------------|------------|
| 0      | 0         | 0             | 0          | 0         | 0             | 0          | null       |
| 1      | 0         | 0             | 0          | 0         | 0             | 0          | null       |
| 2      | 0         | 0             | 0          | 0         | 0             | 0          | null       |

`feat_utab.parquet`: 11,661,848 rows x 4 cols, 64 MB on disk

| column | c0     | c1         | c2             | c3          |
| ---    | ---    | ---        | ---            | ---         |
| str    | str    | str        | str            | str         |
|--------|--------|------------|----------------|-------------|
| column | row_id | utab_n_all | utab_click_all | utab_lv_all |
| dtype  | UInt32 | Int32      | Int32          | Int32       |

| row_id | utab_n_all | utab_click_all | utab_lv_all |
| ---    | ---        | ---            | ---         |
| u32    | i32        | i32            | i32         |
|--------|------------|----------------|-------------|
| 0      | 0          | 0              | 0           |
| 1      | 0          | 0              | 0           |
| 2      | 0          | 0              | 0           |

`feat_ua.parquet`: 11,661,848 rows x 4 cols, 42 MB on disk

| column | c0     | c1       | c2           | c3        |
| ---    | ---    | ---      | ---          | ---       |
| str    | str    | str      | str          | str       |
|--------|--------|----------|--------------|-----------|
| column | row_id | ua_n_all | ua_click_all | ua_lv_all |
| dtype  | UInt32 | Int32    | Int32        | Int32     |

| row_id | ua_n_all | ua_click_all | ua_lv_all |
| ---    | ---      | ---          | ---       |
| u32    | i32      | i32          | i32       |
|--------|----------|--------------|-----------|
| 0      | 0        | 0            | 0         |
| 1      | 0        | 0            | 0         |
| 2      | 0        | 0            | 0         |

`feat_utag.parquet`: 11,661,848 rows x 4 cols, 81 MB on disk

| column | c0     | c1         | c2             | c3          |
| ---    | ---    | ---        | ---            | ---         |
| str    | str    | str        | str            | str         |
|--------|--------|------------|----------------|-------------|
| column | row_id | utag_n_all | utag_click_all | utag_lv_all |
| dtype  | UInt32 | Int32      | Int32          | Int32       |

| row_id | utag_n_all | utag_click_all | utag_lv_all |
| ---    | ---        | ---            | ---         |
| u32    | i32        | i32            | i32         |
|--------|------------|----------------|-------------|
| 0      | 0          | 0              | 0           |
| 1      | 0          | 0              | 0           |
| 2      | 0          | 0              | 0           |

`feat_uv.parquet`: 11,661,848 rows x 4 cols, 32 MB on disk

| column | c0     | c1       | c2           | c3        |
| ---    | ---    | ---      | ---          | ---       |
| str    | str    | str      | str          | str       |
|--------|--------|----------|--------------|-----------|
| column | row_id | uv_n_all | uv_click_all | uv_lv_all |
| dtype  | UInt32 | Int32    | Int32        | Int32     |

| row_id | uv_n_all | uv_click_all | uv_lv_all |
| ---    | ---      | ---          | ---       |
| u32    | i32      | i32          | i32       |
|--------|----------|--------------|-----------|
| 0      | 0        | 0            | 0         |
| 1      | 0        | 0            | 0         |
| 2      | 0        | 0            | 0         |


## 5. 一条完整的 F1 特征向量（random 集第一行，模型实际看到的 84 个数）

矩阵形状 (43027, 84)，dtype float32；meta 列：['row_id', 'user_id', 'video_id', 'tab', 'split', 'is_click', 'long_view', 'is_like', 'is_follow']

meta: {'row_id': 5131746, 'user_id': 427, 'video_id': 3447, 'tab': 1, 'split': 3, 'is_click': 0, 'long_view': 0, 'is_like': 0, 'is_follow': 0} 

| idx | feature            | group    | categorical | value      | nan_share_in_random |
| --- | ---                | ---      | ---         | ---        | ---                 |
| i64 | str                | str      | str         | f64        | f64                 |
|-----|--------------------|----------|-------------|------------|---------------------|
| 0   | tab                | 上下文   | yes         | 1.0000     | 0.0000              |
| 1   | hour               | 上下文   |             | 12.0000    | 0.0000              |
| 2   | weekday            | 上下文   | yes         | 5.0000     | 0.0000              |
| 3   | duration_ms        | 上下文   |             | 72966.0000 | 0.0304              |
| 4   | tab_prior_click    | 上下文   |             | 0.4478     | 0.0000              |
| 5   | user_gap_s         | 上下文   |             | 89.0000    | 0.0000              |
| 6   | user_active_degree | 用户静态 | yes         | 0.0000     | 0.0000              |
| 7   | is_live_streamer   | 用户静态 | yes         | 2.0000     | 0.0000              |
| 8   | is_video_author    | 用户静态 |             | 1.0000     | 0.0000              |
| 9   | follow_user_num    | 用户静态 |             | 59.0000    | 0.0000              |
| 10  | fans_user_num      | 用户静态 |             | 2.0000     | 0.0000              |
| 11  | friend_user_num    | 用户静态 |             | 2.0000     | 0.0000              |
| 12  | register_days      | 用户静态 |             | 1190.0000  | 0.0000              |
| 13  | onehot_feat0       | 用户静态 | yes         | 0.0000     | 0.0000              |
| 14  | onehot_feat1       | 用户静态 | yes         | 1.0000     | 0.0000              |
| 15  | onehot_feat2       | 用户静态 | yes         | 19.0000    | 0.0000              |
| 16  | onehot_feat3       | 用户静态 | yes         | 622.0000   | 0.0000              |
| 17  | onehot_feat4       | 用户静态 | yes         | 1.0000     | 0.0000              |
| 18  | onehot_feat5       | 用户静态 | yes         | 0.0000     | 0.0000              |
| 19  | onehot_feat6       | 用户静态 | yes         | 0.0000     | 0.0000              |
| 20  | onehot_feat7       | 用户静态 | yes         | 24.0000    | 0.0000              |
| 21  | onehot_feat8       | 用户静态 | yes         | 264.0000   | 0.0000              |
| 22  | onehot_feat9       | 用户静态 | yes         | 4.0000     | 0.0000              |
| 23  | onehot_feat10      | 用户静态 | yes         | 2.0000     | 0.0000              |
| 24  | onehot_feat11      | 用户静态 | yes         | 0.0000     | 0.0000              |
| 25  | onehot_feat12      | 用户静态 | yes         | 1.0000     | 0.0000              |
| 26  | onehot_feat13      | 用户静态 | yes         | 0.0000     | 0.0000              |
| 27  | onehot_feat14      | 用户静态 | yes         | 0.0000     | 0.0000              |
| 28  | onehot_feat15      | 用户静态 | yes         | 0.0000     | 0.0000              |
| 29  | onehot_feat16      | 用户静态 | yes         | 0.0000     | 0.0000              |
| 30  | onehot_feat17      | 用户静态 | yes         | 0.0000     | 0.0000              |
| 31  | upload_type        | 视频静态 | yes         | 0.0000     | 0.0000              |
| 32  | video_type         | 视频静态 | yes         | 0.0000     | 0.0000              |
| 33  | tag_first          | 视频静态 | yes         | -1.0000    | 0.0000              |
| 34  | n_tags             | 视频静态 |             | 0.0000     | 0.0000              |
| 35  | music_type         | 视频静态 | yes         | 9.0000     | 0.0000              |
| 36  | aspect             | 视频静态 |             | 1.7778     | 0.0000              |
| 37  | visible_status     | 视频静态 |             | 0.0000     | 0.0000              |
| 38  | video_age_days     | 视频静态 |             | 12.0000    | 0.0000              |
| 39  | video_n_1d         | 滚动统计 |             | 0.0000     | 0.0000              |
| 40  | video_click_1d     | 滚动统计 |             | 0.0000     | 0.0000              |
| 41  | video_lv_1d        | 滚动统计 |             | 0.0000     | 0.0000              |
| 42  | video_n_7d         | 滚动统计 |             | 0.0000     | 0.0000              |
| 43  | video_click_7d     | 滚动统计 |             | 0.0000     | 0.0000              |
| 44  | video_lv_7d        | 滚动统计 |             | 0.0000     | 0.0000              |
| 45  | video_n_all        | 滚动统计 |             | 4.0000     | 0.0000              |
| 46  | video_click_all    | 滚动统计 |             | 2.0000     | 0.0000              |
| 47  | video_lv_all       | 滚动统计 |             | 2.0000     | 0.0000              |
| 48  | video_ctr_7d       | 滚动统计 |             | 0.3806     | 0.0000              |
| 49  | video_ctr_all      | 滚动统计 |             | 0.4005     | 0.0000              |
| 50  | video_lvr_7d       | 滚动统计 |             | 0.2646     | 0.0000              |
| 51  | video_lvr_all      | 滚动统计 |             | 0.3038     | 0.0000              |
| 52  | author_n_1d        | 滚动统计 |             | 2.0000     | 0.0000              |
| 53  | author_click_1d    | 滚动统计 |             | 0.0000     | 0.0000              |
| 54  | author_lv_1d       | 滚动统计 |             | 0.0000     | 0.0000              |
| 55  | author_n_7d        | 滚动统计 |             | 44.0000    | 0.0000              |
| 56  | author_click_7d    | 滚动统计 |             | 25.0000    | 0.0000              |
| 57  | author_lv_7d       | 滚动统计 |             | 23.0000    | 0.0000              |
| 58  | author_n_all       | 滚动统计 |             | 70.0000    | 0.0000              |
| 59  | author_click_all   | 滚动统计 |             | 38.0000    | 0.0000              |
| 60  | author_lv_all      | 滚动统计 |             | 32.0000    | 0.0000              |
| 61  | author_ctr_7d      | 滚动统计 |             | 0.5095     | 0.0000              |
| 62  | author_ctr_all     | 滚动统计 |             | 0.5068     | 0.0000              |
| 63  | author_lvr_7d      | 滚动统计 |             | 0.4421     | 0.0000              |
| 64  | author_lvr_all     | 滚动统计 |             | 0.4144     | 0.0000              |
| 65  | user_n_1d          | 滚动统计 |             | 1224.0000  | 0.0000              |
| 66  | user_click_1d      | 滚动统计 |             | 488.0000   | 0.0000              |
| 67  | user_lv_1d         | 滚动统计 |             | 283.0000   | 0.0000              |
| 68  | user_n_7d          | 滚动统计 |             | 7725.0000  | 0.0000              |
| 69  | user_click_7d      | 滚动统计 |             | 3957.0000  | 0.0000              |
| 70  | user_lv_7d         | 滚动统计 |             | 2610.0000  | 0.0000              |
| 71  | user_ctr_7d        | 滚动统计 |             | 0.5119     | 0.0000              |
| 72  | user_lvr_7d        | 滚动统计 |             | 0.3377     | 0.0000              |
| 73  | utab_n_all         | 滚动统计 |             | 10969.0000 | 0.0000              |
| 74  | utab_click_all     | 滚动统计 |             | 5953.0000  | 0.0000              |
| 75  | utab_ctr_all       | 滚动统计 |             | 0.5424     | 0.0000              |
| 76  | ua_n_all           | 滚动统计 |             | 2.0000     | 0.0000              |
| 77  | ua_click_all       | 滚动统计 |             | 1.0000     | 0.0000              |
| 78  | ua_lv_all          | 滚动统计 |             | 1.0000     | 0.0000              |
| 79  | ua_ctr_all         | 滚动统计 |             | 0.3914     | 0.0000              |
| 80  | utag_n_all         | 滚动统计 |             | 461.0000   | 0.0000              |
| 81  | utag_click_all     | 滚动统计 |             | 282.0000   | 0.0000              |
| 82  | utag_ctr_all       | 滚动统计 |             | 0.6021     | 0.0000              |
| 83  | uv_n_all           | 滚动统计 |             | 0.0000     | 0.0000              |

特征分组数量：上下文 6，用户静态 25，视频静态 8，滚动统计 45，合计 84；类别特征 26 个

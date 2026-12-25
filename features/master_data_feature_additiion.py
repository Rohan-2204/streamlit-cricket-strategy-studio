import pandas as pd
import numpy as np

master_bbb_df = pd.read_excel('data/raw/ipl_bbb_dataset_2026.xlsx', sheet_name='Match_stats')
player_metadata_df = pd.read_excel('data/raw/ipl_bbb_dataset_2026.xlsx', sheet_name='Player_metadata')

# ==========================================
# OPTIMIZED LAG FEATURE GENERATORS
# ==========================================
def make_prev_n_balls_by_bowler_features(
        df, 
        feature_name='line', 
        match_id_col='match_id', 
        innings_col='innings', 
        number_of_balls=6
    ):
    new_cols = {}
    grouped = df.groupby([match_id_col, innings_col, 'bowler'])[feature_name]
    
    suffix = "vs_bowler" if feature_name in ['shot', 'event_occuring'] else "by_bowler"
    for i in range(1, number_of_balls + 1):
        new_cols[f"prev_{i}_balls_{feature_name}_{suffix}"] = grouped.shift(i)
        
    return pd.DataFrame(new_cols, index=df.index)

def make_prev_n_balls_faced_by_batsman_features(df, feature_name='line', match_id_col='match_id', innings_col='innings', number_of_balls=6):
    new_cols = {}
    grouped = df.groupby([match_id_col, innings_col, 'batsman_on_strike'])[feature_name]
    
    suffix = "by_batsman" if feature_name in ['shot', 'event_occuring'] else "faced_by_batsman"
    for i in range(1, number_of_balls + 1):
        new_cols[f"prev_{i}_balls_{feature_name}_{suffix}"] = grouped.shift(i)
        
    return pd.DataFrame(new_cols, index=df.index)

# Initialize master dataframe
master_df = master_bbb_df.copy()

# Map lookups
player_map = player_metadata_df.set_index('player_code')['player_name'].to_dict()
batting_style_map = player_metadata_df.set_index('player_code')['batting_style'].to_dict()
bowling_style_map = player_metadata_df.set_index('player_code')['bowling_style'].to_dict()
role_map = player_metadata_df.set_index('player_code')['role'].to_dict()

wide_extras = ["Wide", "Wide + Byes", "Byes", "Leg Byes"]
bowler_extras = [extra for extra in wide_extras + ['No Ball'] if extra not in ['Byes', 'Leg Byes']]

# Temporary helper lookups for run-outs
master_df['next_batsman_on_strike'] = master_df['batsman_on_strike'].shift(-1)
master_df['next_batsman_non_strike'] = master_df['batsman_non_strike'].shift(-1)
master_df['next_match_id'] = master_df['match_id'].shift(-1)
master_df['next_innings'] = master_df['innings'].shift(-1)
master_df['variation'] = master_df['variation'].astype(str).replace('nan', 'None')

def resolve_run_out_batsman(row):
    if row['wicket_type'] != 'Run-out': return None
    if row['match_id'] != row['next_match_id'] or row['innings'] != row['next_innings']: return row['batsman_on_strike']
    current_pair = {row['batsman_on_strike'], row['batsman_non_strike']}
    next_pair = {row['next_batsman_on_strike'], row['next_batsman_non_strike']}
    dismissed = current_pair - next_pair
    if len(dismissed) == 1: return next(iter(dismissed))
    if row['batsman_on_strike'] not in next_pair: return row['batsman_on_strike']
    if row['batsman_non_strike'] not in next_pair: return row['batsman_non_strike']
    return None

run_out_batsman_dismissed = master_df.apply(resolve_run_out_batsman, axis=1)

# Clean up helper temporary columns safely
master_df.drop(columns=['next_batsman_on_strike', 'next_batsman_non_strike', 'next_match_id', 'next_innings'], inplace=True)


# ==========================================
# BULK COLUMN DICTIONARY (PREVENTS FRAGMENTATION)
# ==========================================
features = {}

# Basic counters & profiles
features['balls_faced_counter'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike']).cumcount() + 1

# Create a temporary DataFrame container to safely hold sequential groupings without causing KeyErrors
temp_df = pd.DataFrame({
    'match_id': master_df['match_id'],
    'innings': master_df['innings'],
    'batsman_on_strike': master_df['batsman_on_strike'],
    'bowler': master_df['bowler'],
    'runs': master_df['runs'],
    'balls_faced_counter': features['balls_faced_counter']
}, index=master_df.index)

features['balls_faced_per_innings'] = temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['balls_faced_counter'].transform('max')
features['batsman_dismissed'] = np.where(
    master_df['wicket_type'].isin(['Bowled', 'Caught', "LBW", 'Stumped', "Hit Wicket", "Obstructing the Field"]), 
    master_df['batsman_on_strike'], 
    np.where(master_df['wicket_type'].isin(['Run-out']), run_out_batsman_dismissed, None) # type: ignore
)

features['bowler_fn'] = master_df['bowler'].map(player_map)
features['batsman_on_strike_fn'] = master_df['batsman_on_strike'].map(player_map)
features['batsman_non_strike_fn'] = master_df['batsman_non_strike'].map(player_map)
features['bowler_bowling_style'] = master_df['bowler'].map(bowling_style_map)
features['batsman_on_strike_batting_style'] = master_df['batsman_on_strike'].map(batting_style_map)
features['batsman_non_strike_batting_style'] = master_df['batsman_non_strike'].map(batting_style_map)

# Runs & Deliveries breakdown
features['runs_off_bat'] = np.where(master_df['extras'] == "No Ball", master_df['runs'] - 1, np.where(master_df['extras'].isin(wide_extras), 0, master_df['runs']))
features['overs_floor'] = master_df.groupby(['match_id', 'innings', 'bowler'])['over'].transform(lambda s: np.floor(s))
features['overs_floor'] = np.where(master_df['over'].isin(range(1,21)), features['overs_floor'], features['overs_floor'] + 1)
features['legal_delivery'] = (~master_df['extras'].isin(['Wide', 'Wide + Byes', 'No Ball'])).astype(int)

# Update temp tracker
temp_df['legal_delivery'] = features['legal_delivery']
temp_df['runs_off_bat'] = features['runs_off_bat']

features['bowler_ball_number_innings'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['legal_delivery'].cumsum()
features['bowler_ball_number_innings'] = np.where(master_df['extras'].isin(['Wide', 'Wide + Byes', 'No Ball']), features['bowler_ball_number_innings'] + 1, features['bowler_ball_number_innings'])
features['bowler_ball_number_total'] = temp_df.groupby('bowler')['legal_delivery'].cumsum()
features['bowler_ball_number_total'] = np.where(master_df['extras'].isin(['Wide', 'Wide + Byes', 'No Ball']), features['bowler_ball_number_total'] + 1, features['bowler_ball_number_total'])

# Boundaries
features['4s'] = np.where(features['runs_off_bat'] == 4, 1, 0)
features['6s'] = np.where(features['runs_off_bat'] == 6, 1, 0)
features['boundaries'] = np.where(np.isin(features['runs_off_bat'], [4, 6]), 1, 0)

temp_df['boundaries'] = features['boundaries']

features['boundaries_per_batsman'] = temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['boundaries'].cumsum()
features['boundaries_per_innings'] = temp_df.groupby(['match_id', 'innings'])['boundaries'].cumsum() 
features['boundaries_by_bowler'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['boundaries'].cumsum()
features['team_runs'] = temp_df.groupby(['match_id', 'innings'])['runs'].cumsum()
features['individual_runs'] = temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['runs_off_bat'].cumsum()

temp_df['individual_runs'] = features['individual_runs']

# Batting Milestones
features['batsman_50_counter'] = ((features['individual_runs'] >= 50) & (temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['individual_runs'].shift(fill_value=0) < 50)).astype(int)
features['batsman_100_counter'] = ((features['individual_runs'] >= 100) & (temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['individual_runs'].shift(fill_value=0) < 100)).astype(int)

# Wickets & Extras
features['wicket_counter'] = np.where(master_df['wicket_type'] == 0, 0, 1)
temp_df['wicket_counter'] = features['wicket_counter']

features['bowler_wickets_per_innings'] = np.where(master_df['wicket_type'].isin(['Run-out', "Obstructing-field", "Handling-the-ball", "Retired Out"]), 0, temp_df.groupby(['match_id', 'innings', 'bowler'])['wicket_counter'].cumsum())
features['bowler_wickets_total_counter'] = np.where(master_df['wicket_type'].isin(['Run-out', "Obstructing-field", "Handling-the-ball", "Retired Out"]), 0, features['wicket_counter'])

temp_df['bowler_wickets_total_counter'] = features['bowler_wickets_total_counter']
features['bowler_wickets_total'] = temp_df.groupby('bowler')['bowler_wickets_total_counter'].transform('sum')

features['bowler_runs_conceded_per_ball'] = np.where(master_df['extras'].isin(['Byes', 'Leg Byes']), 0, master_df['runs'])
features['bowler_runs_conceded_per_innings'] = np.where(master_df['extras'].isin(['Byes', 'Leg Byes']), 0, temp_df.groupby(['match_id', 'innings', 'bowler'])['runs'].cumsum())
features['bowler_extras_conceded_counter'] = np.where(master_df['extras'].isin(bowler_extras), 1, 0)

temp_df['bowler_extras_conceded_counter'] = features['bowler_extras_conceded_counter']
features['bowler_extras_conceded_per_innings'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['bowler_extras_conceded_counter'].cumsum()

overthrows_list = [x for x in master_df['event_occuring'].str.endswith('Overthrows', na=False) if pd.notna(x)]
features['fielding_team_extras_counter'] = np.where(master_df['event_occuring'].isin(overthrows_list), 1, 0)

temp_df['bowling_team'] = master_df['bowling_team']
temp_df['fielding_team_extras_counter'] = features['fielding_team_extras_counter']
features['fielding_team_extras_per_innings'] = temp_df.groupby('bowling_team')['fielding_team_extras_counter'].cumsum()

features['keeper_extras_counter'] = np.where(master_df['extras'].str.contains('Byes', na=False), 1, 0)
temp_df['keeper_extras_counter'] = features['keeper_extras_counter']
features['keeper_extras_per_innings'] = temp_df.groupby('bowling_team')['keeper_extras_counter'].cumsum()

# Technical Counters

batsman_error_shots = [
    'Off the Thigh Pad','Leading Edge','Bottom Edge','Slice','Outside Edge','Off the Glove','Chip','Top Edge','Inside Edge',
    'Swing and Miss','Beaten By Bowler','Off the Helmet','Off the Body','Off The Pads'
]

features['batsman_nic_balls_counter'] = np.where(master_df['event_occuring'].isin(batsman_error_shots), 1, 0)

temp_df['batsman_nic_balls_counter'] = features['batsman_nic_balls_counter']
features['batsman_nic_balls_per_innings'] = temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['batsman_nic_balls_counter'].cumsum()

features['batsman_nic_runs_counter'] = np.where(master_df['event_occuring'].isin(batsman_error_shots), features['runs_off_bat'], 0)
temp_df['batsman_nic_runs_counter'] = features['batsman_nic_runs_counter']
features['batsman_nic_runs_per_innings'] = temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['batsman_nic_runs_counter'].cumsum()

pacer_variations = ['Off Cutter', 'Leg Cutter', 'Knuckle Ball', 'Back of the Hand', 'Slower Ball']
spinner_variations = ['Googly']

features['pacer_variations_counter'] = np.where(master_df['variation'].isin(pacer_variations), 1, 0)
temp_df['pacer_variations_counter'] = features['pacer_variations_counter']
features['pacer_variations_per_innings'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['pacer_variations_counter'].cumsum()

features['spinner_variations_counter'] = np.where(master_df['variation'].isin(spinner_variations), 1, 0)
temp_df['spinner_variations_counter'] = features['spinner_variations_counter']
features['spinner_variations_per_innings'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['spinner_variations_counter'].cumsum()

features['bowler_dot_balls_counter'] = np.where((master_df['runs'] == 0), 1, 0)
temp_df['bowler_dot_balls_counter'] = features['bowler_dot_balls_counter']
features['bowler_dot_balls_per_innings'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['bowler_dot_balls_counter'].cumsum()

for wicket in ['Bowled', 'Caught', 'LBW', 'Stumped']:
    features[f'batsman_{wicket.lower()}_counter'] = np.where(master_df['wicket_type'] == wicket, 1, 0)
    temp_df[f'batsman_{wicket.lower()}_counter'] = features[f'batsman_{wicket.lower()}_counter']
    features[f'batsman_{wicket.lower()}_total'] = temp_df.groupby(['match_id', 'innings', 'batsman_on_strike'])[f'batsman_{wicket.lower()}_counter'].cumsum()

features['dropped_catches_counter'] = np.where(master_df['event_occuring'] == 'Dropped', 1, 0)
temp_df['dropped_catches_counter'] = features['dropped_catches_counter']
features['dropped_catches_per_innings'] = temp_df.groupby(['bowling_team'])['dropped_catches_counter'].cumsum()

features['balls_by_bowler_round_tw_counter'] = np.where(master_df['bowler_angle'] == 'Round the Wicket', 1, 0) 
temp_df['balls_by_bowler_round_tw_counter'] = features['balls_by_bowler_round_tw_counter']
features['balls_by_bowler_round_tw'] = temp_df.groupby(['bowler'])['balls_by_bowler_round_tw_counter'].cumsum()

# Match Phases
features['middle_overs'] = np.where(master_df['over'].between(6.1, 15) & (master_df['match_id'] != "50_0705260730"), 1, np.where(master_df['over'].between(5.5, 15) & (master_df['match_id'] == "50_0705260730"), 1, 0))
features['death_overs'] = np.where(master_df['over'].between(15.1, 20), 1, 0)
features['phase'] = np.where(master_df['powerplay_overs'] == 1, 'Powerplay phase', np.where(features['middle_overs'] == 1, 'Middle phase', 'Death phase'))

# State trackers
features['wickets_after_each_ball'] = temp_df.groupby(['match_id', 'innings'])['wicket_counter'].cumsum()
features['current_score'] = features['team_runs'] - master_df['runs']
features['current_wickets'] = features['wickets_after_each_ball'] - features['wicket_counter']

features['balls_remaining_before_delivery'] = 120 - master_df['ball_number'] + 1
features['balls_remaining_after_delivery'] = features['balls_remaining_before_delivery'] - 1
features['overs_remaining'] = (np.floor(features['balls_remaining_after_delivery'] / 6) + (features['balls_remaining_after_delivery'] % 6) * 0.1)

# Inning contextual properties
first_innings_score = master_df[master_df['innings'] == 1].groupby(['match_id']).agg({'runs': 'sum'}) 

features['batter_balls_faced_before_delivery'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike']).cumcount()
features['batter_balls_faced_after_delivery'] = features['batter_balls_faced_before_delivery'] + 1

features['target'] = np.where(master_df['innings'] == 2, master_df['match_id'].map(first_innings_score['runs']) + 1, None) # type: ignore
features['runs_needed'] = np.where(master_df['innings'] == 2, (features['target'] - features['team_runs']), np.nan)
features['runs_needed'] = np.where(features['runs_needed'] < 0, 0, features['runs_needed'])

features['current_run_rate'] = round(features['team_runs'] * 6 / master_df['ball_number'], 2)
features['required_run_rate_before_delivery'] = np.where(master_df['innings'] == 2, features['runs_needed'] * 6 / features['balls_remaining_before_delivery'].replace(0, np.nan).round(2), np.nan)
features['required_run_rate_after_delivery'] = np.where(master_df['innings'] == 2, features['runs_needed'] * 6 / features['balls_remaining_after_delivery'].replace(0, np.nan).round(2), np.nan)

# Single Ball Batsman Shifts
features['prev_length_vs_batsman'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['length'].shift(1)
features['prev_line_vs_batsman'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['line'].shift(1)
features['prev_shot_by_batsman'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['shot'].shift(1)

# Rolling Performance Performance (Transform windows)
features['last_10_balls_runs_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['runs'].transform(lambda s: s.rolling(10, min_periods=1).sum())
features['last_10_balls_boundaries_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['boundaries'].transform(lambda s: s.rolling(10, min_periods=1).count())
features['last_10_balls_wickets_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['wicket_counter'].transform(lambda s: s.rolling(10, min_periods=1).sum())
features['last_10_balls_dots_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['bowler_dot_balls_counter'].transform(lambda s: s.rolling(10, min_periods=1).sum())
features['last_10_balls_wickets_vs_bat_team'] = temp_df.groupby(['match_id', 'innings'])['wicket_counter'].transform(lambda s: s.rolling(10, min_periods=1).sum())

features['last_30_balls_runs_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['runs'].transform(lambda s: s.rolling(30, min_periods=1).sum())
features['last_30_balls_boundaries_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['boundaries'].transform(lambda s: s.rolling(30, min_periods=1).count())
features['last_30_balls_wickets_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['wicket_counter'].transform(lambda s: s.rolling(30, min_periods=1).sum())
features['last_30_balls_dots_vs_bow_team'] = temp_df.groupby(['match_id', 'innings'])['bowler_dot_balls_counter'].transform(lambda s: s.rolling(30, min_periods=1).sum())
features['last_30_balls_wickets_vs_bat_team'] = temp_df.groupby(['match_id', 'innings'])['wicket_counter'].transform(lambda s: s.rolling(30, min_periods=1).sum())

features['last_6_balls_runs_vs_bowler'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['runs'].transform(lambda s: s.rolling(6, min_periods=1).sum())
features['last_6_balls_boundaries_vs_bowler'] = temp_df.groupby(['match_id', 'innings', 'bowler'])['boundaries'].transform(lambda s: s.rolling(6, min_periods=1).sum())

# Single Ball Bowler Shifts
features['prev_length_by_bowler'] = master_df.groupby(['match_id', 'innings', 'bowler'])['length'].shift(1)
features['prev_line_by_bowler'] = master_df.groupby(['match_id', 'innings', 'bowler'])['line'].shift(1)
features['prev_shot_vs_bowler'] = master_df.groupby(['match_id', 'innings', 'bowler'])['shot'].shift(1)

# Partnership Trackers
features['partnership_id'] = temp_df.groupby(['match_id', 'innings'])['wicket_counter'].cumsum() # type: ignore

temp_df['partnership_id'] = features['partnership_id'] + 1
features['partnership_runs'] = temp_df.groupby(['match_id', 'innings', 'partnership_id'])['runs'].cumsum()


# ==========================================
# FINAL ONE-SHOT BULK CONCATENATION
# ==========================================
# Convert metrics directly into a single consolidated dataframe
features_df = pd.DataFrame(features, index=master_df.index)

# Generate Lag blocks cleanly via the optimized functions
lag_dfs = [
    make_prev_n_balls_by_bowler_features(master_df, feature_name='line'),
    make_prev_n_balls_by_bowler_features(master_df, feature_name='length'),
    make_prev_n_balls_by_bowler_features(master_df, feature_name='shot'),
    make_prev_n_balls_faced_by_batsman_features(master_df, feature_name='line'),
    make_prev_n_balls_faced_by_batsman_features(master_df, feature_name='length'),
    make_prev_n_balls_faced_by_batsman_features(master_df, feature_name='shot'),
    make_prev_n_balls_by_bowler_features(master_df,feature_name='event_occuring'),
    make_prev_n_balls_faced_by_batsman_features(master_df, feature_name='event_occuring')

]

# Merge everything to master_df in one go (No fragments, fast load times)
master_df = pd.concat([master_df, features_df] + lag_dfs, axis=1)
[
    'match_id','venue','batting_team','bowling_team','innings','toss','over','bowler','batsman_on_strike',
    'batsman_non_strike','runs','line','length','body_weight','shot','direction','extras','wicket_type',
    'event_occuring','variation','bowler_angle','powerplay_overs','ball_number','batsman_dismissed','bowler_fn',
    'batsman_on_strike_fn','batsman_non_strike_fn','bowler_bowling_style','batsman_on_strike_batting_style',

    'batsman_non_strike_batting_style','runs_off_bat','boundaries','boundaries_per_batsman','boundaries_per_innings',
    'boundaries_by_bowler','team_runs','individual_runs','wicket_counter','bowler_wickets_per_innings',
    'bowler_runs_conceded_per_ball','bowler_runs_conceded_per_innings','bowler_extras_conceded_counter',
    'bowler_extras_conceded_per_innings','fielding_team_extras_counter','fielding_team_extras_per_innings',
    'keeper_extras_counter','keeper_extras_per_innings','batsman_nic_balls_counter','batsman_nic_balls_per_innings',

    'batsman_nic_runs_counter','batsman_nic_runs_per_innings','pacer_variations_counter','pacer_variations_per_innings',
    'spinner_variations_counter','spinner_variations_per_innings','bowler_dot_balls_counter',
    'bowler_dot_balls_per_innings','batsman_bowled_counter','batsman_bowled_total','batsman_caught_counter',
    'batsman_caught_total','batsman_lbw_counter','batsman_lbw_total','batsman_stumped_counter','batsman_stumped_total',

    'dropped_catches_counter','dropped_catches_per_innings','balls_by_bowler_round_tw_counter','balls_by_bowler_round_tw',
    'middle_overs','death_overs','phase','current_score','current_wickets','balls_remaining_before_delivery',
    'balls_remaining_after_delivery','overs_remaining','batter_balls_faced_before_delivery',
    'batter_balls_faced_after_delivery','target','runs_needed','current_run_rate','required_run_rate_before_delivery',

    'required_run_rate_after_delivery','prev_length_vs_batsman','prev_line_vs_batsman','prev_shot_by_batsman',
    'last_10_balls_runs_vs_bow_team','last_10_balls_boundaries_vs_bow_team','last_10_balls_wickets_vs_bow_team',
    'last_10_balls_dots_vs_bow_team','last_10_balls_wickets_vs_bat_team','last_30_balls_runs_vs_bow_team',
    'last_30_balls_boundaries_vs_bow_team','last_30_balls_wickets_vs_bow_team','last_30_balls_dots_vs_bow_team',

    'last_30_balls_wickets_vs_bat_team','last_6_balls_runs_vs_bowler','last_6_balls_boundaries_vs_bowler',
    'prev_length_by_bowler','prev_line_by_bowler','prev_shot_vs_bowler','prev_1_balls_line_by_bowler',
    'prev_2_balls_line_by_bowler','prev_3_balls_line_by_bowler','prev_4_balls_line_by_bowler',
    'prev_5_balls_line_by_bowler','prev_6_balls_line_by_bowler','prev_1_balls_length_by_bowler',

    'prev_2_balls_length_by_bowler','prev_3_balls_length_by_bowler','prev_4_balls_length_by_bowler',
    'prev_5_balls_length_by_bowler','prev_6_balls_length_by_bowler','prev_1_balls_shot_vs_bowler',
    'prev_2_balls_shot_vs_bowler','prev_3_balls_shot_vs_bowler','prev_4_balls_shot_vs_bowler',
    'prev_5_balls_shot_vs_bowler','prev_6_balls_shot_vs_bowler','prev_1_balls_line_faced_by_batsman',

    'prev_2_balls_line_faced_by_batsman','prev_3_balls_line_faced_by_batsman','prev_4_balls_line_faced_by_batsman',
    'prev_5_balls_line_faced_by_batsman','prev_6_balls_line_faced_by_batsman','prev_1_balls_length_faced_by_batsman',
    'prev_2_balls_length_faced_by_batsman','prev_3_balls_length_faced_by_batsman','prev_4_balls_length_faced_by_batsman',
    'prev_5_balls_length_faced_by_batsman','prev_6_balls_length_faced_by_batsman','prev_1_balls_shot_by_batsman',

    'prev_2_balls_shot_by_batsman','prev_3_balls_shot_by_batsman','prev_4_balls_shot_by_batsman',
    'prev_5_balls_shot_by_batsman','prev_6_balls_shot_by_batsman,','prev_6_balls_shot_by_batsman',
    'partnership_id','partnership_runs'
] # type: ignore
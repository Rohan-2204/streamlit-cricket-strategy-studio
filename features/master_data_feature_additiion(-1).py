import pandas as pd
import numpy as np

master_bbb_df = pd.read_excel('data/raw/ipl_bbb_dataset_2026.xlsx', sheet_name = 'Match_stats')

player_metadata_df = pd.read_excel('data/raw/ipl_bbb_dataset_2026.xlsx', sheet_name = 'Player_metadata')




def make_prev_n_balls_by_bowler_features(
    df,
    feature_name = 'line',
    match_id_col = 'match_id',
    innings_col = 'innings',
    number_of_balls = 6
):
    
    if feature_name == 'shot':
        for i in range(1, number_of_balls + 1):
            df[f"prev_{i}_balls_{feature_name}_vs_bowler"] = (
                df.groupby([match_id_col, innings_col, 'bowler'])[feature_name]
                .shift(i)
            )
    else:
        for i in range(1, number_of_balls + 1):
            df[f"prev_{i}_balls_{feature_name}_by_bowler"] = (
                df.groupby([match_id_col, innings_col, 'bowler'])[feature_name]
                .shift(i)
            )

    return df

def make_prev_n_balls_faced_by_batsman_features(
    df,
    feature_name = 'line',
    match_id_col = 'match_id',
    innings_col = 'innings',
    number_of_balls = 6
):
    if feature_name == 'shot':
        for i in range(1, number_of_balls + 1):
            df[f"prev_{i}_balls_{feature_name}_by_batsman"] = (
                df.groupby([match_id_col, innings_col, 'batsman_on_strike'])[feature_name]
                .shift(i)
            )
    else:
        for i in range(1, number_of_balls + 1):
            df[f"prev_{i}_balls_{feature_name}_faced_by_batsman"] = (
                df.groupby([match_id_col, innings_col, 'batsman_on_strike'])[feature_name]
                .shift(i)
            )
    
    return df



master_df = master_bbb_df.copy()

# Map player codes to player names using a lookup dict
player_map = player_metadata_df.set_index('player_code')['player_name'].to_dict()
batting_style_map = player_metadata_df.set_index('player_code')['batting_style'].to_dict()
bowling_style_map = player_metadata_df.set_index('player_code')['bowling_style'].to_dict()
role_map = player_metadata_df.set_index('player_code')['role'].to_dict()
over_number_mapper = {
    x:y for (x,y) in zip(master_df['over'].unique(),master_df['ball_number'].unique())
}

# over_number_mapper = (
#     master_df[['over', 'ball_number']]
#     .drop_duplicates()
#     .set_index('over')['ball_number']
#     .to_dict()
# )

wide_extras = ["Wide", "Wide + Byes", "Byes", "Leg Byes"]

master_df['balls_faced_counter'] = master_df.groupby([
    'match_id', 'innings', 'batsman_on_strike'
]).cumcount() + 1

master_df['balls_faced_per_innings'] = master_df.groupby([
    'match_id', 'innings', 'batsman_on_strike'
])['balls_faced_counter'].transform('max')

master_df['next_batsman_on_strike'] = master_df['batsman_on_strike'].shift(-1)
master_df['next_batsman_non_strike'] = master_df['batsman_non_strike'].shift(-1)
master_df['next_match_id'] = master_df['match_id'].shift(-1)
master_df['next_innings'] = master_df['innings'].shift(-1)
master_df['variation'] = master_df['variation'].astype(str).replace('nan', 'None')

def resolve_run_out_batsman(row):
    if row['wicket_type'] != 'Run-out':
        return None

    if row['match_id'] != row['next_match_id'] or row['innings'] != row['next_innings']:
        return row['batsman_on_strike']

    current_pair = {row['batsman_on_strike'], row['batsman_non_strike']}
    next_pair = {row['next_batsman_on_strike'], row['next_batsman_non_strike']}
    dismissed = current_pair - next_pair

    if len(dismissed) == 1:
        return next(iter(dismissed))
    if row['batsman_on_strike'] not in next_pair:
        return row['batsman_on_strike']
    if row['batsman_non_strike'] not in next_pair:
        return row['batsman_non_strike']
    return None

run_out_batsman_dismissed = master_df.apply(resolve_run_out_batsman, axis=1)

master_df['batsman_dismissed'] = np.where(
    master_df['wicket_type'].isin(['Bowled', 'Caught', "LBW", 'Stumped', "Hit Wicket", "Obstructing the Field"]), 
    master_df['batsman_on_strike'], 
    np.where(master_df['wicket_type'].isin(['Run-out']), run_out_batsman_dismissed, None) # type: ignore
)

master_df.drop(columns=['next_batsman_on_strike', 'next_batsman_non_strike', 'next_match_id', 'next_innings'], inplace=True)

master_df['bowler_fn'] = master_df['bowler'].map(player_map)
master_df['batsman_on_strike_fn'] = master_df['batsman_on_strike'].map(player_map)
master_df['batsman_non_strike_fn'] = master_df['batsman_non_strike'].map(player_map)
master_df['bowler_bowling_style'] = master_df['bowler'].map(bowling_style_map)
master_df['batsman_on_strike_batting_style'] = master_df['batsman_on_strike'].map(batting_style_map)
master_df['batsman_non_strike_batting_style'] = master_df['batsman_non_strike'].map(batting_style_map)

master_df['runs_off_bat'] = np.where(
    master_df['extras'] == "No Ball",
    master_df['runs'] - 1,
    np.where(master_df['extras'].isin(wide_extras), 0, master_df['runs'])
)


master_df['overs_floor'] = (
    master_df.groupby(['match_id', 'innings', 'bowler'])['over']
    .transform(lambda s: np.floor(s))
)


master_df['overs_floor'] = np.where(
    master_df['over'].isin(range(1,21)),
    master_df['overs_floor'],
    master_df['overs_floor'] + 1
)

master_df['legal_delivery'] = (
    ~master_df['extras'].isin(['Wide', 'Wide + Byes', 'No Ball'])
).astype(int)

master_df['bowler_ball_number_innings'] = (
    master_df.groupby(
        ['match_id', 'innings', 'bowler']
    )['legal_delivery']
    .cumsum()
)

master_df['bowler_ball_number_innings'] = np.where(
    master_df['extras'].isin(['Wide', 'Wide + Byes', 'No Ball']),
    master_df['bowler_ball_number_innings'] + 1,
    master_df['bowler_ball_number_innings']
)

master_df['bowler_ball_number_total'] = master_df.groupby('bowler')['legal_delivery'].cumsum()

master_df['bowler_ball_number_total'] = np.where(
    master_df['extras'].isin(['Wide', 'Wide + Byes', 'No Ball']),
    master_df['bowler_ball_number_total'] + 1,
    master_df['bowler_ball_number_total']
)


master_df['4s'] = np.where(master_df['runs_off_bat'] == 4, 1,0)
master_df['6s'] = np.where(master_df['runs_off_bat'] == 6, 1,0)


master_df['boundaries'] = np.where(master_df['runs_off_bat'].isin([4, 6]).astype(int), 1, 0)
master_df['boundaries_per_batsman'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike']
)['boundaries'].cumsum()

master_df['boundaries_per_innings'] = master_df.groupby(
    ['match_id', 'innings']
)['boundaries'].cumsum() 

master_df['boundaries_by_bowler'] = master_df.groupby(
    ['match_id', 'innings', 'bowler']
)['boundaries'].cumsum()

master_df['team_runs'] = master_df.groupby(['match_id', 'innings'])['runs'].cumsum()
master_df['individual_runs'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['runs_off_bat'].cumsum()

master_df['batsman_50_counter'] = (
    (
        master_df['individual_runs'] >= 50
    ) &
    (
        master_df.groupby(
            ['match_id', 'innings', 'batsman_on_strike']
        )['individual_runs']
        .shift(fill_value=0) < 50
    )
).astype(int)

master_df['batsman_100_counter'] = (
    (
        master_df['individual_runs'] >= 100
    ) &
    (
        master_df.groupby(
            ['match_id', 'innings', 'batsman_on_strike']
        )['individual_runs']
        .shift(fill_value=0) < 100
    )
).astype(int)


master_df['wicket_counter'] = np.where(master_df['wicket_type'] == 0, 0, 1)

master_df['bowler_wickets_per_innings'] = np.where(
    master_df['wicket_type'].isin(['Run-out', "Obstructing-field", "Handling-the-ball", "Retired Out"]),
    0,
    master_df.groupby(['match_id', 'innings', 'bowler'])['wicket_counter'].cumsum()
) 

master_df['bowler_wickets_total_counter'] = np.where(
    master_df['wicket_type'].isin(['Run-out', "Obstructing-field", "Handling-the-ball", "Retired Out"]),
    0,
    master_df['wicket_counter']
)

master_df['bowler_wickets_total'] = master_df.groupby('bowler')['bowler_wickets_total_counter'].sum()

master_df['bowler_runs_conceded_per_ball'] = np.where(
    master_df['extras'].isin(['Byes', 'Leg Byes']),
    0,
    master_df['runs']
)

master_df['bowler_runs_conceded_per_innings'] = np.where(
    master_df['extras'].isin(['Byes', 'Leg Byes']),
    0,
    master_df.groupby(['match_id', 'innings', 'bowler'])['runs'].cumsum()
)

bowler_extras = [extra for extra in wide_extras + ['No Ball'] if extra not in ['Byes', 'Leg Byes']]
master_df['bowler_extras_conceded_counter'] = np.where(
    master_df['extras'].isin(bowler_extras),
    1,
    0
)

master_df['bowler_extras_conceded_per_innings'] = master_df.groupby(
    ['match_id', 'innings', 'bowler'])['bowler_extras_conceded_counter'].cumsum()


overthrows_list = [x for x in master_df['event_occuring'].str.endswith('Overthrows') if pd.notna(x)]

master_df['fielding_team_extras_counter'] = np.where(
    master_df['event_occuring'].isin(overthrows_list),
    1,
    0
)

master_df['fielding_team_extras_per_innings'] = master_df.groupby('bowling_team')['fielding_team_extras_counter'].cumsum()

master_df['keeper_extras_counter'] = np.where(
    master_df['extras'].str.contains('Byes'),
    1,
    0
)

master_df['keeper_extras_per_innings'] = master_df.groupby('bowling_team')['keeper_extras_counter'].cumsum()


batsman_error_shots = [
    'Off the Thigh Pad','Leading Edge','Bottom Edge','Slice','Outside Edge',
    'Off the Glove','Chip','Top Edge','Inside Edge','Swing and Miss','Beaten By Bowler',
    'Off the Helmet','Off the Body','Off The Pads'
]


master_df['batsman_nic_balls_counter'] = np.where(master_df['event_occuring'].isin(batsman_error_shots), 1, 0)

master_df['batsman_nic_balls_per_innings'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike']
)['batsman_nic_balls_counter'].cumsum()

master_df['batsman_nic_runs_counter'] = np.where(
    master_df['event_occuring'].isin(batsman_error_shots), 
    master_df['runs_off_bat'], 
    0
)

master_df['batsman_nic_runs_per_innings'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike']
)['batsman_nic_runs_counter'].cumsum()

pacer_variations = [
    'Off Cutter',
    'Leg Cutter',
    'Knuckle Ball',
    'Back of the Hand',
    'Slower Ball'
]

spinner_variations = [
    'Googly',
]

master_df['pacer_variations_counter'] = np.where(
    master_df['variation'].isin(pacer_variations),
    1,
    0
)

master_df['pacer_variations_per_innings'] = master_df.groupby(
    ['match_id', 'innings', 'bowler'])['pacer_variations_counter'].cumsum()

master_df['spinner_variations_counter'] = np.where(
    master_df['variation'].isin(spinner_variations),
    1,
    0
)

master_df['spinner_variations_per_innings'] = master_df.groupby(
    ['match_id', 'innings', 'bowler'])['spinner_variations_counter'].cumsum()

master_df['bowler_dot_balls_counter'] = np.where(
    (master_df['runs'] == 0),
    1,
    0
)

master_df['bowler_dot_balls_per_innings'] = master_df.groupby(
    ['match_id', 'innings', 'bowler'])['bowler_dot_balls_counter'].cumsum()

master_df['batsman_bowled_counter'] = np.where(
    master_df['wicket_type'] == 'Bowled',
    1,
    0
)

master_df['batsman_bowled_total'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike'])['batsman_bowled_counter'].cumsum()

master_df['batsman_caught_counter'] = np.where(
    master_df['wicket_type'] == 'Caught',
    1,
    0
)

master_df['batsman_caught_total'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike'])['batsman_caught_counter'].cumsum()

master_df['batsman_lbw_counter'] = np.where(
    master_df['wicket_type'] == 'LBW',
    1,
    0
)

master_df['batsman_lbw_total'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike'])['batsman_lbw_counter'].cumsum()

master_df['batsman_stumped_counter'] = np.where(
    master_df['wicket_type'] == 'Stumped',
    1,
    0
)

master_df['batsman_stumped_total'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike'])['batsman_stumped_counter'].cumsum()

master_df['dropped_catches_counter'] = np.where(
    master_df['event_occuring'] == 'Dropped',
    1,
    0
)

master_df['dropped_catches_per_innings'] = master_df.groupby(
    ['bowling_team'])['dropped_catches_counter'].cumsum()

master_df['balls_by_bowler_round_tw_counter'] = np.where(
    master_df['bowler_angle'] == 'Round the Wicket',
    1,
    0
) 

master_df['balls_by_bowler_round_tw'] = master_df.groupby([
    'bowler'
])['balls_by_bowler_round_tw_counter'].cumsum()


master_df['middle_overs'] = np.where(
    master_df['over'].between(6.1, 15) & (master_df['match_id'] != "50_0705260730"),
    1,
    np.where(master_df['over'].between(5.5, 15) & (master_df['match_id'] == "50_0705260730"), 1, 0)
)

master_df['death_overs'] = np.where(
    master_df['over'].between(15.1, 20),
    1,
    0
)


master_df['phase'] = np.where(
    master_df['powerplay_overs'] == 1, 'Powerplay phase',
        np.where(
            master_df['middle_overs'] == 1, 'Middle phase',
            'Death phase'
        )
    )

master_df['wickets_after_each_ball'] = master_df.groupby(['match_id', 'innings'])['wicket_counter'].cumsum()

master_df['current_score'] = master_df['team_runs'] - master_df['runs']
master_df['current_wickets'] = master_df['wickets_after_each_ball'] - master_df['wicket_counter']

master_df['balls_remaining_before_delivery'] = 120 - master_df['ball_number'] + 1

master_df['balls_remaining_after_delivery'] = master_df['balls_remaining_before_delivery'] - 1
master_df['overs_remaining'] =  (np.floor(master_df['balls_remaining_after_delivery'] / 6) + (master_df['balls_remaining_after_delivery'] % 6) *0.1 )

first_innings_score = (master_df[master_df['innings'] == 1].groupby([
    'match_id'
]).agg({'team_runs': 'max'}))


master_df['batter_balls_faced_before_delivery'] = master_df.groupby(
    ['match_id', 'innings', 'batsman_on_strike']
).cumcount()

master_df['batter_balls_faced_after_delivery'] = master_df['batter_balls_faced_before_delivery'] + 1


master_df['target'] = np.where(
    master_df['innings'] == 2,
    master_df['match_id'].map(first_innings_score['team_runs']) + 1,
    None # type: ignore
)

master_df['runs_needed'] = np.where(
    master_df['innings'] == 2 ,
    (master_df['target'] - master_df['team_runs']),
    np.nan
)

master_df['runs_needed'] = np.where(
    master_df['runs_needed'] < 0,
    0,
    master_df['runs_needed']
)

master_df['current_run_rate'] = round(master_df['team_runs']*6/master_df['ball_number'] ,2)

master_df['required_run_rate_before_delivery'] = np.where(
    master_df['innings'] == 2,
    master_df['runs_needed'] * 6 / master_df['balls_remaining_before_delivery'].replace(0, np.nan).round(2),
    np.nan
)

master_df['required_run_rate_after_delivery'] = np.where(
    master_df['innings'] == 2,
    master_df['runs_needed'] * 6 / master_df['balls_remaining_after_delivery'].replace(0, np.nan).round(2),
    np.nan
)

## Previous ball features for batsman

master_df['prev_length_vs_batsman'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['length'].shift(-1)
master_df['prev_line_vs_batsman'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['line'].shift(-1)
master_df['prev_shot_by_batsman'] = master_df.groupby(['match_id', 'innings', 'batsman_on_strike'])['shot'].shift(-1)




## Momentum Features - Last 10 & 30 balls performance of the batting team, bowling team and the bowler
master_df['last_10_balls_runs_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['runs_off_bat']
    .transform(lambda s: s.rolling(10, min_periods=1).sum())
)

master_df['last_10_balls_boundaries_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['boundaries']
    .transform(lambda s: s.rolling(10, min_periods=1).count())
)

master_df['last_10_balls_wickets_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['wicket_counter']
    .transform(lambda s: s.rolling(10, min_periods=1).sum())
)

master_df['last_10_balls_dots_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['bowler_dot_balls_counter']
    .transform(lambda s: s.rolling(10, min_periods=1).sum())
)

master_df['last_10_balls_wickets_vs_bat_team'] = (
    master_df.groupby(['match_id', 'innings'])['wicket_counter']
    .transform(lambda s: s.rolling(10, min_periods=1).sum())
)

## 30 balls
master_df['last_30_balls_runs_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['runs_off_bat']
    .transform(lambda s: s.rolling(30, min_periods=1).sum())
)

master_df['last_30_balls_boundaries_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['boundaries']
    .transform(lambda s: s.rolling(30, min_periods=1).count())
)

master_df['last_30_balls_wickets_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['wicket_counter']
    .transform(lambda s: s.rolling(30, min_periods=1).sum())
)

master_df['last_30_balls_dots_vs_bow_team'] = (
    master_df.groupby(['match_id', 'innings'])['bowler_dot_balls_counter']
    .transform(lambda s: s.rolling(30, min_periods=1).sum())
)

master_df['last_30_balls_wickets_vs_bat_team'] = (
    master_df.groupby(['match_id', 'innings'])['wicket_counter']
    .transform(lambda s: s.rolling(30, min_periods=1).sum())
)






## Momentum features for bowler 
master_df['last_6_balls_runs_vs_bowler'] = (
    master_df.groupby(['match_id', 'innings', 'bowler'])['runs_off_bat']
    .transform(lambda s: s.rolling(6, min_periods=1).sum())
)

master_df['last_6_balls_boundaries_vs_bowler'] = (
    master_df.groupby(['match_id', 'innings', 'bowler'])['runs_off_bat']
    .transform(lambda s: s.rolling(6, min_periods=1).count())
)


## Reactive Features - Previous ball features for the bowler

master_df['prev_length_by_bowler'] = master_df.groupby(['match_id', 'innings', 'bowler'])['length'].shift(-1)
master_df['prev_line_by_bowler'] = master_df.groupby(['match_id', 'innings', 'bowler'])['line'].shift(-1)
master_df['prev_shot_vs_bowler'] = master_df.groupby(['match_id', 'innings', 'bowler'])['shot'].shift(-1)

master_df = make_prev_n_balls_by_bowler_features(master_df, feature_name='line', number_of_balls=6)
master_df = make_prev_n_balls_by_bowler_features(master_df, feature_name='length', number_of_balls=6)
master_df = make_prev_n_balls_by_bowler_features(master_df, feature_name='shot', number_of_balls=6)

master_df = make_prev_n_balls_faced_by_batsman_features(master_df, feature_name='line', number_of_balls=6)
master_df = make_prev_n_balls_faced_by_batsman_features(master_df, feature_name='length', number_of_balls=6)
master_df = make_prev_n_balls_faced_by_batsman_features(master_df, feature_name='shot', number_of_balls=6)



## Partnerships
master_df['partnership_id'] = (
    master_df.groupby(['match_id', 'innings'])['wicket_counter']
    .cumsum()
)

master_df['partnership_runs'] = (
    master_df.groupby(
        ['match_id', 'innings', 'partnership_id']
    )['runs']
    .cumsum()
)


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
import pandas as pd
import numpy as np

from features.master_data_feature_additiion import master_df
from utils.utils import (
    get_batting_profile
)

col_list = master_df.columns




list_unimp = [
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
    'last_10_balls_dots_vs_bow_team', 'last_30_balls_runs_vs_bow_team', 'last_30_balls_boundaries_vs_bow_team',
    'last_30_balls_wickets_vs_bow_team','last_30_balls_dots_vs_bow_team',

    'last_10_balls_wickets_vs_bat_team',
    'last_30_balls_wickets_vs_bat_team', 'last_6_balls_runs_vs_bowler','last_6_balls_boundaries_vs_bowler',
    'prev_length_by_bowler','prev_line_by_bowler','prev_shot_vs_bowler','prev_1_balls_line_by_bowler',
    'prev_2_balls_line_by_bowler','prev_3_balls_line_by_bowler','prev_4_balls_line_by_bowler',
    'prev_5_balls_line_by_bowler','prev_6_balls_line_by_bowler','prev_1_balls_length_by_bowler',
    'prev_2_balls_length_by_bowler','prev_3_balls_length_by_bowler','prev_4_balls_length_by_bowler',
    'prev_5_balls_length_by_bowler','prev_6_balls_length_by_bowler','prev_1_balls_shot_vs_bowler',
    'prev_2_balls_shot_vs_bowler','prev_3_balls_shot_vs_bowler','prev_4_balls_shot_vs_bowler',
    'prev_5_balls_shot_vs_bowler','prev_6_balls_shot_vs_bowler',
    
    'prev_1_balls_line_faced_by_batsman',
    'prev_2_balls_line_faced_by_batsman','prev_3_balls_line_faced_by_batsman','prev_4_balls_line_faced_by_batsman',
    'prev_5_balls_line_faced_by_batsman','prev_6_balls_line_faced_by_batsman','prev_1_balls_length_faced_by_batsman',
    'prev_2_balls_length_faced_by_batsman','prev_3_balls_length_faced_by_batsman','prev_4_balls_length_faced_by_batsman',
    'prev_5_balls_length_faced_by_batsman','prev_6_balls_length_faced_by_batsman','prev_1_balls_shot_by_batsman',
    'prev_2_balls_shot_by_batsman','prev_3_balls_shot_by_batsman','prev_4_balls_shot_by_batsman',
    'prev_5_balls_shot_by_batsman','prev_6_balls_shot_by_batsman,','prev_6_balls_shot_by_batsman',
    'partnership_id','partnership_runs'
]
# batter_profile_df = master_df.groupby(['batting_team', 'batsman_on_strike']).agg({
#     'runs_off_bat': 'sum',
#     'batsman_on_strike': 'count',
#     'innings' : 'count'
# })

df = master_df.copy()

# --------------------------------------------------
# Pace / Spin classification 
# --------------------------------------------------

pace_styles = [
    'Right-arm Fast',
    'Right-arm Fast Medium',
    'Left-arm Fast',
    'Left-arm Fast Medium',
    'Right-arm Medium',
    'Left-arm Medium'
]

df['bowling_type'] = np.where(
    df['bowler_bowling_style'].isin(pace_styles),
    'pace',
    'spin'
)

# --------------------------------------------------
# Helper
# --------------------------------------------------

def average(group) :
    wickets = group['wicket_counter'].sum()
    runs = group['runs_off_bat'].sum()

    return np.nan if wickets == 0 else round((runs/wickets), 2)


def strike_rate(group):
    balls = len(group)
    runs = group['runs_off_bat'].sum()

    return np.nan if balls == 0 else round((runs / balls) * 100, 2)

def dismissal_rate(group):
    balls = len(group)
    dismissals = group['wicket_counter'].sum()

    return np.nan if balls == 0 else round((dismissals / balls) * 100, 2)

def dot_ball_percentage(group):
    balls = len(group)
    dots = len(group[group['runs'] == 0])

    return np.nan if balls == 0 else round((dots/balls) *100 ,2)


def add_batter_metrics_by_category(
    profile_df,
    df,
    category_col
):

    for category in df[category_col].dropna().unique():

        temp_df = df[df[category_col] == category]

        temp = pd.DataFrame({
            f'{category.lower().replace(" " , "_")}_sr':
                temp_df.groupby('batsman_on_strike')
                .apply(strike_rate),

            f'{category.lower().replace(" " , "_")}_avg':
                temp_df.groupby('batsman_on_strike')
                .apply(average),

            f'{category.lower().replace(" " , "_")}_dismissal_rate' :
                temp_df.groupby('batsman_on_strike')
                .apply(dismissal_rate),

            f'{category.lower().replace(" " , "_")}_dots_%' :
                temp_df.groupby('batsman_on_strike')
                .apply(dot_ball_percentage)
        })

        profile_df = profile_df.merge(
            temp,
            left_on='player',
            right_index=True,
            how='left'
        )

    return profile_df

# --------------------------------------------------
# Base batter_profile_df
# --------------------------------------------------

batter_profile_df = pd.DataFrame({
    'player': sorted(df['batsman_on_strike'].dropna().unique())
})



batter_profile_df = batter_profile_df.merge(
    df[['match_id', 'innings', 'batsman_on_strike', 'batsman_on_strike_fn', 'batsman_on_strike_batting_style']].dropna().drop_duplicates(),
    left_on = 'player',
    right_on = 'batsman_on_strike',
    how= 'left'
)

# --------------------------------------------------
# Overall
# --------------------------------------------------

# batter_profile_df2 = get_batting_profile(
#     df,
#     ['batsman_on_strike']
# )

overall = df.groupby('batsman_on_strike').agg(
    runs=("runs_off_bat", "sum"),
    balls=("runs_off_bat", "size"),
    dismissals=("wicket_counter", "sum"),
    fours=("4s", "sum"),
    sixes=("6s", "sum"),
    half_centuries=("batsman_50_counter", "sum"),
    centuries=("batsman_100_counter", "sum"),
    boundaries=("boundaries", "sum"),
    dots=("runs_off_bat", lambda x: (x == 0).sum()),
    singles=("runs_off_bat", lambda x: (x == 1).sum()),
    twos=("runs_off_bat", lambda x: (x == 2).sum()),
    threes=("runs_off_bat", lambda x: (x == 3).sum()),
    bowled_dismissals = ('batsman_bowled_counter', 'sum'),
    caught_dismissals = ('batsman_caught_counter', 'sum'),
    lbw_dismissals = ('batsman_lbw_counter', 'sum'),
    stumped_dismissals = ('batsman_stumped_counter', 'sum'),
)

batter_profile_df = batter_profile_df.merge(
    overall,
    left_on='player',
    right_index=True,
    how='left'
)

batter_profile_df["dot_ball_pct"] = (
        batter_profile_df["dots"] * 100 / batter_profile_df["balls"]
    ).round(2)
    
batter_profile_df['overall_sr'] = (
    batter_profile_df['runs'] / batter_profile_df['balls'] * 100
).round(2)

batter_profile_df['overall_avg'] = (
    batter_profile_df['runs'] /
    batter_profile_df['dismissals'].replace(0, np.nan)
).round(2)

batter_profile_df['boundary_pct'] = (
    batter_profile_df['boundaries'] /
    batter_profile_df['balls'] * 100
).round(2)


batter_profile_df['balls_per_boundary'] = (
    batter_profile_df['balls']/
    batter_profile_df['boundaries']
).round(2)

batter_profile_df['balls_per_4s'] = (
    batter_profile_df['balls'] /
    batter_profile_df['fours']
).round(2)

batter_profile_df['balls_per_6s'] = (
    batter_profile_df['balls'] /
    batter_profile_df['sixes']
).round(2)

batter_profile_df['dismissal_rate'] = (
    batter_profile_df['dismissals'] /
    batter_profile_df['balls'] * 100
).round(2)


# --------------------------------------------------
# Dot Ball %
# --------------------------------------------------
dot_pct = (
    df.assign(dot=(df['runs_off_bat'] == 0).astype(int))
    .groupby('batsman_on_strike')
    .agg(
        dots=('dot', 'sum'),
        balls=('dot', 'size')
    )
)

dot_pct['dot_ball_pct'] = (
    dot_pct['dots'] / dot_pct['balls'] * 100
).round(2)


batter_profile_df = batter_profile_df.merge(
    dot_pct[['dot_ball_pct']],
    left_on='player',
    right_index=True,
    how='left'
)


for col in [
    'phase',
    'bowler_bowling_style',
    'line',
    'length',
    'variation'
]:
    batter_profile_df = add_batter_metrics_by_category(
        profile_df = batter_profile_df,
        df = df,
        category_col = col
    )

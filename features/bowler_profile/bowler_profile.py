'''bowler_profile_df



economy
wicket_rate

pp_economy
middle_economy
death_economy

yorker_pct
short_pct
good_length_pct

dot_ball_pct
boundary_conceded_pct'''

import pandas as pd
import numpy as np

from features.master_data_feature_additiion import master_df


df = master_df.copy()
df['variation_counter'] = df['spinner_variations_counter'] + df['pacer_variations_counter']

def economy_rate(group):

    runs_conceded = group['bowler_runs_conceded_per_ball'].sum()
    balls = group['bowler_ball_number_total'].max()

    return np.nan if balls == 0 else round((runs_conceded*6/balls),2)

def strike_rate(group):

    wickets = group['bowler_wickets_total_counter'].sum()
    balls = group['bowler_ball_number_total'].max()

    return np.nan if wickets == 0 else round((balls/wickets),2)

def bowler_average(group):

    runs_conceded = group['bowler_runs_conceded_per_ball'].sum()
    wickets = group['bowler_wickets_total_counter'].sum()

    return np.nan if wickets == 0 else round((runs_conceded/wickets), 2)

def dot_ball_percentage(group):
    balls = len(group)
    dots = len(group[group['runs'] == 0])

    return np.nan if balls == 0 else round((dots/balls) *100 ,2)


def add_bowler_metrics_by_category(
    profile_df,
    df,
    category_col
):

    for category in df[category_col].dropna().unique():

        temp_df = df[df[category_col] == category]

        temp = pd.DataFrame({
            f"{category.lower().replace(' ', '_')}_economy":
                temp_df.groupby('bowler').apply(economy_rate),

            f"{category.lower().replace(' ', '_')}_avg":
                temp_df.groupby('bowler').apply(bowler_average),

            f"{category.lower().replace(' ', '_')}_strike_rate":
                temp_df.groupby('bowler').apply(strike_rate),

            f"{category.lower().replace(' ', '_')}_dots_%":
                temp_df.groupby('bowler').apply(dot_ball_percentage)
        })

        profile_df = profile_df.merge(
            temp,
            left_on='player',
            right_index=True,
            how='left'
        )

    return profile_df


# def add_metric_by_category(
#     profile_df,
#     df,
#     category_col,
#     metric_func,
#     metric_suffix
# ):
#     for category in df[category_col].dropna().unique():

#         temp = (
#             df[df[category_col] == category]
#             .groupby('bowler')
#             .apply(metric_func)
#             .rename(
#                 f"{str(category).lower().replace(' ', '_')}_{metric_suffix}"
#             )
#         )

#         profile_df = profile_df.merge(
#             temp,
#             left_on='player',
#             right_index=True,
#             how='left'
#         )

#     return profile_df

bowler_profile_df = pd.DataFrame({
    'player': sorted(df['bowler'].dropna().unique()), 
})




bowler_profile_df = bowler_profile_df.merge(
    df[['bowler', 'bowler_fn', 'bowler_bowling_style']].dropna().drop_duplicates(),
    left_on = 'player',
    right_on = 'bowler',
    how= 'left'
)


overall = df.groupby('bowler').agg(
    runs_conceded = ('bowler_runs_conceded_per_ball', 'sum'),
    balls = ('bowler_ball_number_total', 'max'),
    wickets = ('bowler_wickets_total_counter', 'sum'),
    dot_balls = ('bowler_dot_balls_counter', 'sum'),
    bowled_dismissals = ('batsman_bowled_counter', 'sum'),
    caught_dismissals = ('batsman_caught_counter', 'sum'),
    lbw_dismissals = ('batsman_lbw_counter', 'sum'),
    stumped_dismissals = ('batsman_stumped_counter', 'sum'),
    round_the_wicket = ('balls_by_bowler_round_tw_counter', 'sum'),
    extras = ('bowler_extras_conceded_counter', 'sum'),
    batsman_not_in_control_balls = ('batsman_nic_balls_counter', 'sum'),
    boundaries=('boundaries', 'sum'),
    fours = ('4s', 'sum'),
    sixes = ('6s', 'sum'),
    
)


bowler_profile_df = bowler_profile_df.merge(
    overall,
    left_on= 'player',
    right_index=True,
    how = 'left'
)


bowler_profile_df['overall_eco'] = (
    bowler_profile_df['runs_conceded'] *6 / bowler_profile_df['balls']
).round(2)

bowler_profile_df['overall_avg'] = (
    bowler_profile_df['runs_conceded']/bowler_profile_df['wickets']
).round(2)

bowler_profile_df['overall_sr'] = (
    bowler_profile_df['balls'] / bowler_profile_df['wickets']
).round(2)

bowler_profile_df['balls_per_boundary_conc'] = (
    bowler_profile_df['balls'] /
    bowler_profile_df['boundaries']
).round(2)


bowler_profile_df['balls_per_4s_conc'] = (
    bowler_profile_df['balls'] /
    bowler_profile_df['fours']
).round(2)

bowler_profile_df['balls_per_6s_conc'] = (
    bowler_profile_df['balls'] /
    bowler_profile_df['sixes']
).round(2)

bowler_profile_df['balls_per_boundary'] = (
    bowler_profile_df['boundaries'] * 100/
    bowler_profile_df['balls'] 
).round(2)

bowler_profile_df['dot_ball_pct'] = (
    bowler_profile_df['dot_balls'] * 100/ 
    bowler_profile_df['balls']
).round(2)

# -------------------
# Phase average
# -------------------


for phase in df['phase'].dropna().unique():

    phase_df = df[df['phase'] == phase]

    temp = pd.DataFrame({
        f'{phase}_economy':
            phase_df.groupby('bowler').apply(economy_rate),

        f'{phase}_average':
            phase_df.groupby('bowler').apply(bowler_average),

        f'{phase}_strike_rate':
            phase_df.groupby('bowler').apply(strike_rate)
    })

    bowler_profile_df = bowler_profile_df.merge(
        temp,
        left_on='player',
        right_index=True,
        how='left'
    )


# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'line',
#     economy_rate,
#     'economy'
# )

# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'line',
#     bowler_average,
#     'avg'
# )


# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'line',
#     strike_rate,
#     'strike_rate'
# )


# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'length',
#     economy_rate,
#     'economy'
# )

# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'length',
#     bowler_average,
#     'avg'
# )

# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'length',
#     strike_rate,
#     'strike_rate'
# )

# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'variation',
#     economy_rate,
#     'economy'
# )

# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'variation',
#     bowler_average,
#     'avg'
# )


# bowler_profile_df = add_metric_by_category(
#     bowler_profile_df,
#     df,
#     'variation',
#     strike_rate,
#     'strike_rate'
# )

for col in ['line', 'length', 'variation', 'body_weight']:
    bowler_profile_df = add_bowler_metrics_by_category(
        bowler_profile_df,
        df,
        col
    )



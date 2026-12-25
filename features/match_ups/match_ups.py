import streamlit as st
import pandas as pd
import numpy as np
from streamlit_extras.metric_cards import style_metric_cards
# from features.master_data_feature_additiion import master_df
# from features.batter_profiles.batter_profile import batter_profile_df
# from features.bowler_profile.bowler_profile import bowler_profile_df

from utils.utils import *
from models.tactical_model import run_wickets_runs_tactical_simulations




master_df = st.session_state.master_df.copy()

pitch_coord_df = st.session_state.pitch_coord_df.copy()
ground_angles_df = st.session_state.ground_angles_df.copy()
selected_team = st.session_state.get("selected_team")
bowling_type_map = st.session_state.bowling_type_map
model_params = st.session_state.model_params
model_params = st.session_state.model_params

if 'selected_batsman' not in st.session_state:
    st.session_state.selected_batsman = ''

if 'selected_bowler' not in st.session_state:
    st.session_state.selected_bowler = ''

if 'rival_team' not in st.session_state:
    st.session_state.rival_team = None

if 'own_team_role' not in st.session_state:
    st.session_state.own_team_role = 'Batting'

if 'rival_team_role' not in st.session_state:
    st.session_state.rival_team_role = 'Bowling'

if 'params_changed' not in st.session_state:
    st.session_state.params_changed = False

# batter_bowler_matchups_df = pd.DataFrame({
#     'bowler' : df['bowler'].dropna().unique(),
#     'batsman' : df['batsman_on_strike'].dropna().unique()
# })

# batter_bowl_style_matchup_df = df.groupby(['batsman_on_strike', 'bowler_bowling_style']).reset_index(drop = True)


def get_batter_bowler_selection_components(
    df,
    selected_team,
    rival_team,
    own_team_role,
    rival_team_role
):

    
    if own_team_role == 'Batting':
    
        selected_batsman = st.selectbox(
            "Select Batsman",
            options = df[
                    df['batting_team'] == selected_team, 'batsman_on_strike_fn'
                ].dropna().unique(),
            key = 'batsman_selector'
        )
    
        selected_bowler = st.selectbox(
            "Select Bowler",
            options = df[
                    df['batting_team'] == rival_team, 'bowler_fn'
                ].dropna().unique(),
            key = 'bowler_selector'
        )

    else:
        selected_batsman = st.selectbox(
            "Select Batsman",
            options = df[
                    df['batting_team'] == rival_team, 'batsman_on_strike_fn'
                ].dropna().unique(),
            key = 'batsman_selector'
        )
    
        selected_bowler = st.selectbox(
            "Select Bowler",
            options = df[
                    df['batting_team'] == selected_team, 'bowler_fn'
                ].dropna().unique(),
            key = 'bowler_selector'
        )

    return selected_batsman, selected_bowler


@st.dialog
def select_matchup_params(
    master_df
):
    """
    Streamlit dialog to select your team and opposition team players to match-up against.
    """

    df = master_df.copy()

    with st.form("matchup_params_form"):
        st.write("Select Matchup Parameters")



        own_team_role = st.selectbox(
            "Select What Role You Want to Analyze for Your Team",
            options=['Batting', 'Bowling'],
            default = 'Batting',
            key = 'role_selector'
        )

        rival_team_role = 'Bowling' if own_team_role == 'Batting' else 'Batting'

        rival_team = st.selectbox(
                'Select Opposition',
                options = [team for team in df['batting_team'].dropna().unique() if team != selected_team]
            )
        
        if own_team_role == 'Batting':

            selected_batsman = st.selectbox(
                "Select Batsman",
                options = df[
                        df['batting_team'] == selected_team, 'batsman_on_strike_fn'
                    ].dropna().unique(),
                key = 'batsman_selector'
            )

            selected_bowler = st.selectbox(
                "Select Bowler",
                options = df[
                        df['batting_team'] == rival_team, 'bowler_fn'
                    ].dropna().unique(),
                key = 'bowler_selector'
            )
        else:

            selected_batsman = st.selectbox(
                "Select Batsman",
                options = df[
                        df['batting_team'] == rival_team, 'batsman_on_strike_fn'
                    ].dropna().unique(),
                key = 'batsman_selector'
            )

            selected_bowler = st.selectbox(
                "Select Bowler",
                options = df[
                        df['batting_team'] == selected_team, 'bowler_fn'
                    ].dropna().unique(),
                key = 'bowler_selector'
            )

        submitted = st.form_submit_button("Proceed with Matchup Analysis")

        
        if submitted:
            st.session_state.selected_batsman = selected_batsman
            st.session_state.selected_bowler = selected_bowler
            st.session_state.rival_team = rival_team
            st.session_state.own_team_role = own_team_role
            st.session_state.rival_team_role = rival_team_role
            st.session_state.params_changed = True

            return selected_batsman, selected_bowler





with st.sidebar:

    with st.expander("Change Matchup Parameters", expanded=False):


        selected_team = st.selectbox(
            'Select Your Team',
            options = [team for team in master_df['batting_team'].dropna().unique()],
            default = st.session_state.get('selected_team', None),
            key = 'team_change_if_needed'
        )

        rival_team = st.selectbox(
            'Select Opposition',
            options = [team for team in master_df['batting_team'].dropna().unique() if team != selected_team],
            default = st.session_state.get('rival_team', None),
            key = 'rival_team_change_if_needed'
        )

        own_team_role = st.selectbox(
            "Select What Role You Want to Analyze for Your Team",
            options=['Batting', 'Bowling'],
            default=st.session_state.get('own_team_role', 'Batting'),
            key='role_selector'
        )

        rival_team_role = 'Bowling' if own_team_role == 'Batting' else 'Batting'

        st.session_state.params_changed = True
        st.session_state.rival_team = rival_team
        st.session_state.own_team_role = own_team_role
        st.session_state.rival_team_role = rival_team_role
        st.session_state.selected_team = selected_team

        
        (st.session_state.selected_batsman, 
        st.session_state.selected_bowler) = get_batter_bowler_selection_components(
                                                    df = master_df,
                                                    selected_team = selected_team,
                                                    rival_team = rival_team,
                                                    own_team_role = own_team_role,
                                                    rival_team_role = rival_team_role
                                                )

    selected_batsman = st.session_state.selected_batsman
    selected_bowler = st.session_state.selected_bowler
    
    
    matchup_bbb_df = master_df[
        (master_df['batsman_on_strike_fn'] == selected_batsman) &
        (master_df['bowler_fn'] == selected_bowler)
    ].reset_index(drop = True)
    
    matchup_bbb_df['unq_match_id'] =(
        # 'No ' 
        # + matchup_bbb_df['match_id'].str.partition("_")[0]
        "At "
        + matchup_bbb_df['venue']
        + " v/s "
        + matchup_bbb_df['bowling_team']
    )

    match_choice = st.multiselect(
        "Choose the matches you want Analyze",
        options = list(matchup_bbb_df['unq_match_id'].unique()),
        default = list(matchup_bbb_df['unq_match_id'].unique()),
        key = 'match_choice'
    )

    phase_selector = st.multiselect(
        "Select Phases to Analyze",
        options = matchup_bbb_df['phase'].dropna().unique(),
        default = matchup_bbb_df['phase'].dropna().unique(),
        key = 'phase_selector_matchups'
    )

    innings_filter = st.multiselect(
        "Choose Innings (Either one or Both)",
        options = [1,2],
        default = 1,
        key = 'innings_choice'
    )


if st.session_state.params_changed:

    selected_batsman = st.session_state.selected_batsman
    selected_bowler = st.session_state.selected_bowler

    matchup_bbb_df = matchup_bbb_df[
        (matchup_bbb_df['unq_match_id'].isin(match_choice)) &
        (matchup_bbb_df['phase'].isin(phase_selector)) &
        (matchup_bbb_df['innings'].isin(innings_filter))
    ].reset_index(drop = True)

    batter_profile_df = get_batting_profile(
        matchup_bbb_df,
        group_cols = ['batsman_on_strike_fn']
    )

    bowler_profile_df = get_bowling_profile(
        matchup_bbb_df,
        group_cols = ['bowler_fn']
    )


    st.subheader(f"{selected_batsman} Batting Profile against {selected_bowler} Bowler")
    # st.dataframe(batter_profile)
    kpis_df = pd.DataFrame({
        "kpis": [
            "runs", "balls", "fours", "sixes",
            "dots", "dismissals", "bat_overall_sr",
            'overall_avg', 'bowl_overall_sr',
            "balls_per_boundary", "bowled_dismissals", "lbw_dismissals",
            "caught_dismissals", "stumped_dismissals",
        ],
        "alias": [
            "Runs Scored", "Balls Faced", "Fours Hit", "Sixes Hit",
            "Dot Balls ", "Dismissals", "Batsman Strike Rate",
            'Bowling Average', 'Bowler Strike Rate'
            "Balls per Boundary", "Bowled Dismissals", "LBW Dismissals",
            "Caught Dismissals", "Stumped Dismissals",
        ]
    })

    n_cols = int(np.floor(len(kpis_df)//2))

    for start in range(0, len(kpis_df), n_cols):

        cols = st.columns(n_cols)

        for col, (_, row) in zip(cols, kpis_df.iloc[start:start+n_cols].iterrows()):
            with col:

                if row['kpis'] in batter_profile_df.columns:
                    st.metric(
                        label=row["alias"],
                        value=batter_profile_df.loc[
                            (batter_profile_df['batsman_on_strike_fn'] == selected_batsman)
                            , row["kpis"]].iloc[0] # type: ignore
                    )
                else:
                    st.metric(
                        label=row["alias"],
                        value=bowler_profile_df.loc[
                            (bowler_profile_df['bowler_fn'] == selected_bowler)
                            , row["kpis"]].iloc[0] # type: ignore
                    )

    style_metric_cards(
        background_color = "#2d2d2d",
        border_radius_px = 10,
        border_left_color = '#C45916',
        box_shadow = True
    )

    shot_count_df = matchup_bbb_df.groupby('shot').agg({
                        'number' : 'count'
                    }).sort_values(by = 'number', ascending = False)

    shot_count_df['percent'] = (shot_count_df['number']/sum(shot_count_df['number'])) *100

    fig = go.Figure(
        shot_count_df
    )

    fig.add_trace(
        go.Bar(
            x = 'percent',
            y = 'shot'
        )
    )

    st.plotly_chart(fig)












bowlers_context_features = [

    'innings', 'bowler', 'phase','bowler_bowling_style', 'batsman_on_strike_batting_style', 'variation', 'body_weight',
    'target','runs_needed','current_run_rate', 'current_score','current_wickets', 'batsman_nic_runs_counter', 'event_occuring',
    'required_run_rate_before_delivery','balls_remaining_before_delivery',
    'last_10_balls_runs_vs_bow_team','last_10_balls_boundaries_vs_bow_team','last_10_balls_wickets_vs_bow_team',
    'last_10_balls_dots_vs_bow_team', 'last_30_balls_runs_vs_bow_team', 'last_30_balls_boundaries_vs_bow_team',
    'last_30_balls_wickets_vs_bow_team','last_30_balls_dots_vs_bow_team', 'last_6_balls_runs_vs_bowler','last_6_balls_boundaries_vs_bowler',
    'prev_length_by_bowler','prev_line_by_bowler','prev_shot_vs_bowler','prev_1_balls_line_by_bowler',
    'prev_2_balls_line_by_bowler','prev_3_balls_line_by_bowler','prev_4_balls_line_by_bowler',
    'prev_5_balls_line_by_bowler','prev_6_balls_line_by_bowler','prev_1_balls_length_by_bowler',
    'prev_2_balls_length_by_bowler','prev_3_balls_length_by_bowler','prev_4_balls_length_by_bowler',
    'prev_5_balls_length_by_bowler','prev_6_balls_length_by_bowler','prev_1_balls_shot_vs_bowler',
    'prev_2_balls_shot_vs_bowler','prev_3_balls_shot_vs_bowler','prev_4_balls_shot_vs_bowler',
    'prev_5_balls_shot_vs_bowler','prev_6_balls_shot_vs_bowler',

]










bowlers_action_features = [
    'batsman_on_strike',
    'line',
    'length',
]



(bowlers_scenario_df, og_scenario_df_1) = run_wickets_runs_tactical_simulations(
    input_df = master_df,
    params = model_params,
    context_features= bowlers_context_features,
    action_features=bowlers_action_features,
    bowler_in_question = 'Shami',

)



batters_context_features =  [
    'innings', 'batsman_on_strike', 'bowler', 'phase', 'variation', 'body_weight', 'event_occuring',
    'target','runs_needed','current_run_rate', 'current_score','current_wickets',
    'required_run_rate_before_delivery', 'balls_remaining_before_delivery',
    'last_10_balls_runs_vs_bow_team', 'last_10_balls_dots_vs_bow_team', 'last_30_balls_wickets_vs_bow_team',
    'last_10_balls_wickets_vs_bat_team', 'last_10_balls_boundaries_vs_bow_team','last_30_balls_dots_vs_bow_team',
    'partnership_runs', 'batsman_nic_balls_counter','prev_1_balls_line_faced_by_batsman',
    'prev_2_balls_line_faced_by_batsman','prev_3_balls_line_faced_by_batsman',
    'prev_4_balls_line_faced_by_batsman','prev_5_balls_line_faced_by_batsman',
    'prev_1_balls_length_faced_by_batsman','prev_2_balls_length_faced_by_batsman',
    'prev_3_balls_length_faced_by_batsman','prev_4_balls_length_faced_by_batsman',
    'prev_5_balls_length_faced_by_batsman','prev_6_balls_length_faced_by_batsman',
    'prev_1_balls_shot_by_batsman','prev_2_balls_shot_by_batsman',
    'prev_3_balls_shot_by_batsman','prev_4_balls_shot_by_batsman', 'prev_6_balls_line_faced_by_batsman',
    'prev_5_balls_shot_by_batsman','prev_6_balls_shot_by_batsman'
]

batters_action_features = [
    'bowler_bowling_style',
    'line',
    'length'
]

(batters_scenario_df, og_scenario_df_2) = run_wickets_runs_tactical_simulations(
    input_df=master_df,
    params=model_params,
    context_features=batters_context_features,
    action_features=batters_action_features,
    batsman_in_question='Kohli'
)

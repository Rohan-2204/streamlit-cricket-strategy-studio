import streamlit as st
import pandas as pd
from streamlit_extras.metric_cards import style_metric_cards


from models.tactical_model import *
from utils.utils import *

st.set_page_config(
    "Bowler Profile",
    page_icon = "🏏",
    initial_sidebar_state= 'expanded',
    layout='wide'
)


if 'show_bowler_predictive_analysis' not in st.session_state:
    st.session_state.show_bowler_predictive_analysis = False


#### Bowling Analysis ------- Results satisfactory

bowling_context_features = [
    'innings', 'bowler_fn', 'phase','bowler_bowling_style', 'body_weight', 'event_occuring',
    'target','runs_needed','current_run_rate', 'current_score','current_wickets', 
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



# --- 1. Session State Initialization ---
master_df = st.session_state.master_df.copy()
# bowler_profile_df = st.session_state.bowler_profile_df.copy()
pitch_coord_df = st.session_state.pitch_coord_df.copy()
selected_team = st.session_state.get("selected_team")
model_params = st.session_state.model_params
bowling_type_map = st.session_state.bowling_type_map
ground_angles_df = st.session_state.ground_angles_df.copy()
team_color_df = st.session_state.get('team_color_df')





@st.cache_data(show_spinner="Running runs & wickets simulation...")
def cached_run_wickets_runs_tactical_simulations(
    input_df,
    params,
    context_features=[],
    action_features=[],
    batsman_in_question = None,
    bowler_in_question= None,
    bowling_type_in_question = None
):
    return run_wickets_runs_tactical_simulations(
        input_df=input_df,
        params=params,
        context_features=context_features,
        action_features=action_features,
        bowler_in_question=bowler_in_question
    )


@st.cache_data(show_spinner="Running shot predictor...")
def cached_run_shot_predictor_simulations(
    input_df,
    context_features=[],
    params = {},
    action_features=[],
    bowler_in_question=None,
    batsman_in_question = None,
    bowling_type_in_question =None
):
    return run_shot_predictor_simulations(
        input_df=input_df,
        context_features=context_features,
        action_features=action_features,
        params=params,
        bowler_in_question=bowler_in_question
    )


@st.cache_data(show_spinner="Calculating shot outcomes...")
def cached_run_shot_weighted_outcomes(
    input_df,
    shot_scenarios_df,     
    _runs_model,            
    _wickets_model,         
    _label_encoders,        
    context_features=[],
    action_features=[]
):
    return run_shot_weighted_outcomes(
        input_df=input_df,
        shot_scenarios_df=shot_scenarios_df,
        runs_model=_runs_model,
        wickets_model=_wickets_model,
        label_encoders=_label_encoders,
        context_features=context_features,
        action_features=action_features
    )






# --- 2. Sidebar Filters (Bowler Context) ---
with st.sidebar:
    chosen_team = st.selectbox(
        "Your Team (Bowling Side)",
        options=master_df['bowling_team'].unique(),
        index=list(master_df['bowling_team'].unique()).index(selected_team) if selected_team in master_df['bowling_team'].unique() else 0,
        key='chosen_bowling_team',
    )

    team_bowling_df_bbb = master_df.query('bowling_team == @chosen_team').reset_index().copy()

    team_bowling_df_bbb['unq_match_id'] = (
        "At " + team_bowling_df_bbb['venue'] + " v/s " + team_bowling_df_bbb['batting_team']
    )

    match_choice = st.multiselect(
        "Choose the matches to Analyze",
        options=list(team_bowling_df_bbb['unq_match_id'].unique()),
        default=list(team_bowling_df_bbb['unq_match_id'].unique()),
        key='bowler_match_choice'
    )

    team_bowling_df_bbb = team_bowling_df_bbb.loc[
        team_bowling_df_bbb['unq_match_id'].isin(match_choice)
    ].reset_index(drop=True)

    bowler_choice = st.selectbox(
        'Select Bowler for Analysis',
        options=team_bowling_df_bbb['bowler_fn'].unique(),
        index=0,
        key='selected_bowler'
    )

    innings_filter = st.multiselect(
        "Choose Innings",
        options=[1, 2],
        default=[1, 2],
        key='bowler_innings_choice'
    )

# --- 3. Main Filter Bar ---
cols = st.columns([1, 1])

with cols[0]:
    phase_select = st.multiselect(
        'Select Match Phase',
        options=list(team_bowling_df_bbb['phase'].unique()),
        default=list(team_bowling_df_bbb['phase'].unique()),
        key='bowler_chosen_phase'
    )

# Slicing dataframe to specific bowler context
team_bowling_df_bbb = team_bowling_df_bbb.loc[
    (team_bowling_df_bbb['innings'].isin(innings_filter)) &
    (team_bowling_df_bbb['phase'].isin(phase_select)) &
    (team_bowling_df_bbb['bowler_fn'] == bowler_choice)
].reset_index(drop=True)


team_bowling_df_bbb['bowling_type'] = np.where(
    team_bowling_df_bbb['bowler_bowling_style'].isin(bowling_type_map['pace']),
    'pace',
    'spin'
)


bowler_profile_df = get_bowling_profile(
    team_bowling_df_bbb,
    ['bowler_fn'],
)


with cols[1]:
    batting_style_selector = st.multiselect(
        "Filter vs Batsman Handedness",
        options=list(team_bowling_df_bbb['batsman_on_strike_batting_style'].unique()),
        default=list(team_bowling_df_bbb['batsman_on_strike_batting_style'].unique()),
        key='vs_batsman_hand'
    )
    if 'batsman_on_strike_batting_style' in team_bowling_df_bbb.columns:
        team_bowling_df_bbb = team_bowling_df_bbb.loc[
            team_bowling_df_bbb['batsman_on_strike_batting_style'].isin(batting_style_selector)
        ].reset_index(drop=True)

# --- 4. Bowler Performance KPIs ---
st.subheader(f"Performance Metrics: {bowler_choice}")

# Map columns to human-readable bowler performance cards
bowler_kpi_map = pd.DataFrame({
    "kpi": [
        "runs_conceded", "balls", "wickets", "overall_eco", 'bowl_overall_avg', 'bowl_overall_sr',
        "dot_balls", "fours", "sixes",
        "bowled_dismissals", "lbw_dismissals", "caught_dismissals", "stumped_dismissals", 
        'balls_per_boundary_conc', 'balls_per_4s_conc', 'balls_per_6s_conc', 'dot_ball_pct'
    ],
    "alias": [
        "Runs", "Deliveries", "Wickets", "Economy Rate", 'Bowling Average', 
        'Strike Rate', "Dot Balls", "Fours", "Sixes",
        "Bowled Dismissals", "LBW Dismissals", "Caught Dismissals", "Stumped Dismissals",
        'Balls per Boundary', 'Balls per 4s', 'Balls per 6s', 'Dot Ball %'
    ]
})

# Filter out stats dynamically based on aggregate structure or session data mapping
n_cols = 5


for start in range(0, len(bowler_kpi_map), n_cols):
    metric_cols = st.columns(n_cols)
    for col, (_, row) in zip(metric_cols, bowler_kpi_map.iloc[start:start+n_cols].iterrows()):
        with col:
            # Fallback calculation logic directly from filtered bbb dataframe if profile table lacks matching row
            
            st.metric(
                label = row["alias"], 
                value = bowler_profile_df[row['kpi']]
            )


style_metric_cards(
    background_color = "#2d2d2d",
    # background_color = team_color_df.loc[
    #     team_color_df['team_name'] == selected_team, 'primary_color'
    # ].reset_index(drop = True).iloc[0],
    border_radius_px = 10,
    border_size_px= 3,
    border_left_color = team_color_df.loc[
        team_color_df['team_name'] == selected_team, 'primary_color'
    ].reset_index(drop = True).iloc[0],
    box_shadow = True
)


# --- 5. On-Pitch Tactical Heatmaps ---
st.markdown("---")
st.subheader("Delivery Distribution & Control Heatmaps")

heatmap_metrics_df = pd.DataFrame({
    'metrics': [
        'strike_rate', 
        'average',
        'dot_ball_pct',
        'boundary_pct', 
    ],
    'alias': [
        'Srike Rate',
        "Average",
        'Dot Ball %',
        'Boundary Conceded %'
    ],
    'reverse_colors' : [
        True,
        True,
        False,
        True
    ],
    "max_threshold" : [
        'max',
        'max',
        'max',
        'max',
    ]
})

heatmap_cols = st.columns(len(heatmap_metrics_df))


for i, rows in heatmap_metrics_df.iterrows():
    with heatmap_cols[i]: # type: ignore
        # st.markdown(f"**{rows['alias']}**")
        with st.columns([1,2])[1]:

            
            batting_style = st.radio(
                " ",
                options = list(team_bowling_df_bbb['batsman_on_strike_batting_style'].unique()),
                # selection_mode = 'multi',
                # default = list(team_bowling_df_bbb['batsman_on_strike_batting_style'].unique()),
                label_visibility = 'hidden',
                key = f'righty_lefty_pills_{i}'
            )
        
        st.markdown(
            f"""
            <div style="text-align: center;
            font-size : 20px;">
                <strong> {rows['alias']}</strong>
            </div>
            """,
            unsafe_allow_html=True
        )
        # Adjust aggregator for rates vs pure volume
        # agg = 'mean' if 'pct' in rows['metrics'] else 'sum'
        
        # Injecting clean geometric pitch coordinate mapper
        heatmap_fig = plot_bowler_pitch_heatmap(
            team_bowling_df_bbb,
            pitch_coords=pitch_coord_df,
            bowler_name = bowler_choice,
            bowling_type = team_bowling_df_bbb['bowling_type'][0],
            batting_style = batting_style,
            metric=rows['metrics'],
            # agg_func=agg,
            pitch_color='#c9a777',
            # reverse_colors = rows['reverse_colors']
        )
        
        # Quick title swap hack to represent Bowler Focus rather than Batter view
        # heatmap_fig.update_layout(title=dict(text=f"{rows['alias']} Layout"))
        st.plotly_chart(
            heatmap_fig,  # type: ignore
            width = 'stretch', 
            key=f"bowler_hm_{rows['metrics']}"
        )

        
filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    available_lines = list(team_bowling_df_bbb['line'].dropna().unique())
    selected_lines = st.multiselect(
        "Filter Line",
        options=available_lines,
        default=available_lines,
        key="bowling_wagon_wheel_line_filter"
    )

with filter_col2:
    available_lengths = list(team_bowling_df_bbb['length'].dropna().unique())
    selected_lengths = st.multiselect(
        "Filter Length",
        options=available_lengths,
        default=available_lengths,
        key="bowling_wagon_wheel_length_filter"
    )

with filter_col3:
    available_shots = list(team_bowling_df_bbb['shot'].dropna().unique())
    selected_shots = st.multiselect(
        "Filter Shots",
        options = available_shots,
        default = available_shots,
        key = "bowling_shots_wagon_wheel"
    )


filtered_df = team_bowling_df_bbb.copy()

if selected_lines and 'line' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['line'].isin(selected_lines)]

if selected_lengths and 'length' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['length'].isin(selected_lengths)]

if selected_shots and 'shot' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['shot'].isin(selected_shots)]

fig = plot_player_field_partitions_with_runs(
    # ground_fig=fig,
    ground_angles_df=ground_angles_df,
    master_df=filtered_df,
    player_name=bowler_choice,
    player_in_question='bowler',
    batting_style = batting_style_selector
)


st.plotly_chart(
    fig,
    key = "bowler_field_partitions",
)


# --- 7. Predictive Simulation Suite ---
st.markdown("---")
st.subheader("Simulated Bowler Action Strategies")

bowling_action_features = st.multiselect(
    'Select Tactical Actions to Model',
    options=['line', 'length', 'variation', 'bowler_angle', 'batsman_on_strike_batting_style'],
    default=['line', 'length'],
    key='select_bowling_action_features'
)

if st.button(
    'Run Predictive Analysis', 
    key='bowler_pred_btn', 
    type='primary'
):

    st.session_state.show_bowler_predictive_analysis = True
    st.rerun()



if 'show_bowler_predictive_analysis' in st.session_state and (st.session_state.show_bowler_predictive_analysis == True):

    # Run the model logic using the selected bowleroice
    (
        # scenarios_output_df,
        label_encoders,
        runs_model,
        wickets_model)  = cached_run_wickets_runs_tactical_simulations( # type: ignore
        input_df=master_df,
        params = model_params,
        context_features=bowling_context_features,
        action_features=bowling_action_features,
        bowler_in_question=bowler_choice
    )


    (
        shot_scenario_df,
        shot_label_encoders,
        shot_model) = cached_run_shot_predictor_simulations(
        input_df= master_df,
        context_features=bowling_context_features,
        action_features=bowling_action_features,
        params=model_params,
        bowler_in_question= bowler_choice
    )

    # st.write('Step A: Shot predictor/probability')
    # st.dataframe(shot_scenario_df)

    (
        shot_breakdown_df, 
        delivery_expectation, 
        final_scenario_df
    ) = cached_run_shot_weighted_outcomes( # type: ignore
        input_df = team_bowling_df_bbb,
        shot_scenarios_df = shot_scenario_df,
        _runs_model=runs_model,
        _wickets_model= wickets_model,
        _label_encoders=shot_label_encoders,
        context_features = bowling_context_features,
        action_features = bowling_action_features,
    )


    with st.expander("Detailed Analysis Results"):
    

        _,_,colp = st.columns(3)

        with colp:

            phase_chooser = st.segmented_control(
                "Select phase for Results",
                options = team_bowling_df_bbb['phase'].unique(),
                width = 'stretch',
                selection_mode = 'multi',
                key = 'phase_selector_heatmap'

            )



        # bowler_profile_matrix = bowler_scenario_df.groupby(['phase'] + bowling_action_features).agg( # type: ignore
        #     scenarios_evaluated=('exp_runs', 'count'),
        #     exp_runs_median=('exp_runs', 'median'),
        #     exp_runs_mean=('exp_runs', 'mean'),
        #     exp_wicket_prob_mean=('wicket_prob', 'mean'),
        #     total_wicket_opportunities=('wicket_prob', 'sum')
        # ).reset_index().sort_values(by='exp_wicket_prob_mean', ascending=False)
        
        profile_matrix = final_scenario_df.loc[
            final_scenario_df['phase'].isin(phase_chooser) &
            final_scenario_df['innings'].isin(innings_filter)
        ].reset_index(drop = True)


        profile_matrix['sr'] = profile_matrix['runs_per_ball'] * 100
        profile_matrix['bowling_avg'] = (
            profile_matrix['runs_per_ball'] / profile_matrix['wickets_per_ball']
        )
        profile_matrix['balls_per_wicket'] = 1/profile_matrix['wickets_per_ball']


                            

        predictive_heatmap_df = pd.DataFrame({
            'labels' : [
                'Wicket probability', 
                'Runs Conceded',
                # 'Projected Runs per 100 Balls', 
                # 'High Pressure Runs', 
                # "Maximum Runs of a Line Length", 
                'Projected Bowling Averages',
                # 'Expected balls per wicket (For each Line and Length)',
            ],
            'metrics' : [
                'wickets_per_ball',
                'runs_per_ball',
                # 'sr', 
                # 'high_pressure_runs_floor', 
                # 'max_damage_ceiling', 
                'bowling_avg',
                # 'balls_per_wicket',
            
            ],
            'agg_func' : [
                'mean', 
                'mean', 
                # 'sum', 
                # 'sum', 
                'mean',
                # 'mean'
            ],
            "max_threshold" : [
                'max',
                'max',
                'max',
            ]
            
        })

        heatmap_metrics2 = st.multiselect(
            'Select Metrics to Visualize',
            options= predictive_heatmap_df['labels'].unique(),
            max_selections= 5,
            # default= list(predictive_heatmap_df['labels'].unique())[0:3],
            key = 'select_metrics_to_visualize_heatmap2'
        )

        st.write('')
        st.markdown(
            f"""
            <div style="text-align: center;
            font-size : 25px;">
                <strong> Per-ball Expected Metrics considering all shots played against {bowler_choice} for each Line and Length  </strong>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.write('')
        st.write('')
        st.write('')

        if len(heatmap_metrics2) > 0:
            
            colz = st.columns(len(heatmap_metrics2))


            for i, rows in predictive_heatmap_df[
                    predictive_heatmap_df['labels'].isin(heatmap_metrics2)
                ].iterrows():

                with colz[i]:
                    st.markdown(
                        f"""
                        <div style="text-align: center;
                        font-size : 20px;">
                            <strong> {rows['labels']}  </strong>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    st.plotly_chart(
                        plot_bowler_pitch_heatmap(
                            profile_matrix,
                            pitch_coord_df,
                            bowler_name=bowler_choice,
                            batting_style=batting_style_selector[1],
                            metric=rows['metrics'],
                            agg_func=rows['agg_func'],
                            pitch_color = '#c9a777',
                            title_text= rows['labels']
                        ),
                        key = f'exp_runs_wkts_maps_{i}'
                    )

            st.write('---')
            st.write('')

        else :

            st.error("Please select 1/more metric(s) to display on the pitch heatmaps.")

        
        # bowling_action_selector_simulations = st.selectbox(
        #     "Choose Bowling Style",
        #     options = team_batting_df_bbb['bowler_bowling_style'].unique(),
        #     index = 0,
        #     # default= team_batting_df_bbb['bowler_bowling_style'].unique()[0],
        #     key = 'model_bowling_action_selected'
        # )



        # st.write("Step B: Shot result probability")
        # st.dataframe(shot_breakdown_df)

##### Authenticity sorted. Now build batter and bowler runs wickets heatmaps

        if delivery_expectation is not None:

            delivery_expectation_by_phase = delivery_expectation[
                delivery_expectation['phase'].isin(phase_chooser)
            ].reset_index(drop = True)

            predictive_heatmap_df_2 = pd.DataFrame({
                'labels' : [
                    'Expected Runs Conceded', 
                    '',
                    'Wicket Probabilities'
                    # 'High Pressure Runs', 
                    # 'Typical Runs', 
                    # "Maximum Runs of a Line Length", 
                    # 'Total Wickets in 100 balls'
                ], 
                'metrics' : [
                    'bowler_runs_conceded', 
                    '', 
                    'bowler_wicket_exp',                    
                    # 'max_damage_ceiling', 
                    # 'exp_wkts_per_100_balls'
                ],
                'agg_func' : [
                    'sum', 
                    '', 
                    'sum', 
                    # 'sum', 
                    # 'sum'
                ],
                "max_threshold" : [
                    'max',
                    '',
                    'max',
                ]
            })
        
            # heatmap_metrics2 = st.multiselect(
            #     'Select Metrics to Visualize',
            #     options= predictive_heatmap_df['labels'].unique(),
            #     max_selections= 5,
            #     # default= list(predictive_heatmap_df['labels'].unique())[0:3],
            #     key = 'select_metrics_to_visualize_heatmap3'
            # )

            n_cols = 3
            st.markdown(
                f"""
                <div style="text-align: center;
                font-size : 25px;">
                    <strong> Expected per-ball Metrics considering best shot played against {bowler_choice} for each Line and Length  </strong>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.write('')
            st.write('')
            st.write('')
            colz = st.columns(n_cols)
        
        
            for i, rows in predictive_heatmap_df_2.iterrows():
        
                with colz[i]:
                    if i % 2 == 0:
                        # st.text(rows['labels'])
                        st.markdown(
                            f"""
                            <div style="text-align: center;
                            font-size : 12px;">
                                <strong> {rows['labels']}  </strong>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        st.plotly_chart(
                            plot_bowler_pitch_heatmap(
                                delivery_expectation_by_phase,
                                pitch_coord_df,
                                bowler_name= bowler_choice,
                                # batting_style= batting_style_selector[1],
                                metric = rows['metrics'],
                                agg_func = rows['agg_func'],
                                pitch_color = '#c9a777',
                                title_text= rows['labels']
                            ),
                            key = f'exp_shot_runs_map_{i}'
                        )
                    else:

                        st.markdown("**Most Probable Shots by Line Length and Phase **")
                        st.dataframe(
                            delivery_expectation[[
                                'phase',
                                'line',
                                'length',
                                'highest_prob_shot',
                                'highest_shot_probability'
                            ]].round(2).rename(
                                    columns = {
                                        'phase' : "Phase",
                                        'line' : "Line",
                                        'length' : "Length",
                                        'highest_prob_shot' : "Best Shot",
                                        'highest_shot_probability' : 'Shot Prob'
                                    }
                                ),
                            hide_index = True,
                            width = 'stretch',
                            key = f'exp_runs_map_{i}'
                        )









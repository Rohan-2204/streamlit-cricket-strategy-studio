import streamlit as st
import pandas as pd
import numpy as np
# from features.master_data_feature_additiion import master_df
# from features.batter_profiles.batter_profile import batter_profile_df
from streamlit_extras.metric_cards import style_metric_cards
from streamlit_extras.great_tables import  great_tables

from great_tables import GT


from models.tactical_model import *

from utils.utils import *

st.set_page_config(
    "Batsman Profile",
    page_icon = "🏏",
    initial_sidebar_state= 'expanded',
    layout='wide'
)


master_df = st.session_state.master_df.copy()
# batter_profile_df = st.session_state.batter_profile_df.copy()
# batter_profile_df2 = st.session_state.batter_profile_df2.copy()
pitch_coord_df = st.session_state.pitch_coord_df.copy()
ground_angles_df = st.session_state.ground_angles_df.copy()
selected_team = st.session_state.get("selected_team")
bowling_type_map = st.session_state.bowling_type_map
model_params = st.session_state.model_params
team_color_df = st.session_state.get('team_color_df')


# st.dataframe(batter_profile_df)
# st.dataframe(batter_profile_df2)

if 'show_predictive_analysis' not in st.session_state:
    st.session_state.show_predictive_analysis = False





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
        batsman_in_question=batsman_in_question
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
        batsman_in_question=batsman_in_question
    )


# @st.cache_data(show_spinner="Calculating shot outcomes...")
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





with st.sidebar:

    chosen_team = st.selectbox(
        "Your Team",
        options = master_df['batting_team'].unique(),
        index = list(master_df['batting_team'].unique()).index(selected_team),
        key = 'chosen_team',
    )

    team_batting_df_bbb = master_df.query('batting_team == @chosen_team').reset_index().copy()

    team_batting_df_bbb['unq_match_id'] =(
        # 'No ' 
        # + team_batting_df_bbb['match_id'].str.partition("_")[0]
        "At "
        + team_batting_df_bbb['venue']
        + " v/s "
        + team_batting_df_bbb['bowling_team']
    )

    match_choice = st.multiselect(
        "Choose the matches you want Analyze",
        options = list(team_batting_df_bbb['unq_match_id'].unique()),
        default = list(team_batting_df_bbb['unq_match_id'].unique()),
        key = 'match_choice'
    )

    team_batting_df_bbb = team_batting_df_bbb.loc[
        (team_batting_df_bbb['unq_match_id'].isin(match_choice)) 
    ].reset_index(drop = True)

    batsman_choice = st.selectbox(
        'Select Batsman for Analysis',
        options = team_batting_df_bbb['batsman_on_strike_fn'].unique(),
        index = 0,
        key = 'selected_batsman'
    )

    innings_filter = st.multiselect(
        "Choose Innings (Either one or Both)",
        options = [1,2],
        default = 1,
        key = 'innings_choice'
    )



cols = st.columns([1,1])

with cols[0]:

    phase_select = st.multiselect(
        'Select Phase',
        options = team_batting_df_bbb['phase'].unique(),
        default = team_batting_df_bbb['phase'].unique()[0],
        key = 'chosen_phase'
    )

    # st.write((master_df[master_df['batsman_on_strike_fn'] == 'Samson']).reset_index())


team_batting_df_bbb = team_batting_df_bbb.loc[
    # (team_batting_df_bbb['unq_match_id'].isin(match_choice)) 
    (team_batting_df_bbb['innings'].isin(innings_filter)) &
    (team_batting_df_bbb['phase'].isin(phase_select)) &
    (team_batting_df_bbb['batsman_on_strike_fn'] == batsman_choice)
].reset_index(drop = True)

team_batting_df_bbb['bowling_type']  = np.where(
    team_batting_df_bbb['bowler_bowling_style'].isin(bowling_type_map['pace']),
    'pace',
    'spin'
) 


with cols[1]:

    bowling_action_selector = st.multiselect(
        "Choose Bowling Style",
        options = team_batting_df_bbb['bowler_bowling_style'].unique(),
        default= team_batting_df_bbb['bowler_bowling_style'].unique()[0],
        key = 'bowling_action_selected'
    )

    team_batting_df_bbb = team_batting_df_bbb.loc[
        (team_batting_df_bbb['bowler_bowling_style'].isin(bowling_action_selector))
    ].reset_index(drop = True)

    # st.write((team_batting_df_bbb.reset_index(drop = True)))



batter_profile_df = get_batting_profile(
    team_batting_df_bbb,
    ['batsman_on_strike_fn']
)

kpis_df = pd.DataFrame({
    "kpis": [
        "runs", "balls", "fours", "sixes",
        "dots", 
        "dismissals", "bat_overall_sr",
        "balls_per_boundary", "bowled_dismissals", "lbw_dismissals",
        "caught_dismissals", "stumped_dismissals",
        "half_centuries", "centuries"
    ],
    "alias": [
        "Runs Scored", "Balls Faced", "Fours Hit", "Sixes Hit",
        "Dots Faced", 
        "Dismissals", "Strike Rate",
        "Balls per Boundary", "Bowled Dismissals", "LBW Dismissals",
        "Caught Dismissals", "Stumped Dismissals",
        "Half Centuries", "Centuries"
    ]
})


n_cols = int(np.floor(len(kpis_df)//2))
# st.write(n_cols)

for start in range(0, len(kpis_df), n_cols):

    cols = st.columns(n_cols)

    for col, (_, row) in zip(cols, kpis_df.iloc[start:start+n_cols].iterrows()):
        with col:
            st.metric(
                label=row["alias"],
                value=batter_profile_df.loc[
                    (batter_profile_df['batsman_on_strike_fn'] == batsman_choice) 
                    
                    # & (batter_profile_df['innings'].isin(innings_filter)) &
                    # (batter_profile_df['match_id'].isin(match_choice))
                    , row["kpis"]].iloc[0] # type: ignore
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


body_weight_df = team_batting_df_bbb.groupby(['bowler_bowling_style', 'body_weight']).agg(
    number_of_balls = ('legal_delivery', 'sum'),
    total_runs = ('runs_off_bat', 'sum'),
    wickets = ('wicket_counter', 'sum'),
    false_shots = ('batsman_nic_balls_counter', 'sum')

).reset_index().rename(
    columns = {
        'number_of_balls': 'Number of Deliveries',
        'total_runs' : 'Runs Scored',
        'wickets' : 'Wickets Lost',
        'false_shots' : 'Number of False Shots' 
    }
)

bowling_type_body_w_dict = {
    bowl_type : list(team_batting_df_bbb.loc[
        team_batting_df_bbb['bowler_bowling_style'].isin([bowl_type]),'body_weight'
    ].unique()) for bowl_type in bowling_action_selector
}

with st.expander("Trigger Movements", expanded = False):

    table = (
        GT(body_weight_df)
        .tab_header(title=f"{batsman_choice} Phasewise Trigger Movements by Bowling Type", subtitle = f"v/s Bowling Styles {', '.join(bowling_action_selector)}")
        .tab_stub(rowname_col="body_weight", groupname_col="bowler_bowling_style")
        # .cols_hide(columns="region")
    )

    great_tables(table)





### ------ On-Pitch Heatmaps -------- ###

heatmap_metrics_df = pd.DataFrame({
    'metrics' : [
        'strike_rate', 
        'average',
        'dot_ball_pct', 
        # 'boundary_pct', 
        'batsman_nic_balls_counter'
    ],
    'alias' : [
        'Srike Rate', 
        "Average",
        'Dot Ball %', 
        # 'Boundary %', 
        'Shots not in Control'
    ],
    'agg_func' : [
        '',
        '',
        '',
        'sum'
    ],
    'max_threshold' : [
        250,
        'max',
        'max',
        'max'
    ]
})

st.markdown(
    f"""
    <div style="text-align: center;
    font-size : 28px;">
        <strong> Batter Metrics Heatmaps </strong>
    </div>
    """,
    unsafe_allow_html=True
)

heatmap_cols = st.columns(len(heatmap_metrics_df))

for i,rows in heatmap_metrics_df.iterrows():

    with heatmap_cols[i]: # type: ignore
        
        # st.text(rows['alias'])
        with st.columns(3)[1]:

            bowling_type = st.radio(
            " ",
            options= ['Pace', 'Spin'],
            # selection_mode = 'multi',
            # default = ['Pace', 'Spin'],
            label_visibility = 'hidden',
            key = f'pace_spin_pills_{i}'
        )
        st.markdown(
            f"""
            <div style="text-align: center;
            font-size : 20px;">
                <strong> {rows['alias']}  </strong>
            </div>
            """,
            unsafe_allow_html=True
        )
        heatmap_fig = plot_batsman_pitch_heatmap(
            team_batting_df_bbb,
            pitch_coord_df,
            batsman_choice,
            bowling_type = bowling_type.lower(),
            batting_style= team_batting_df_bbb[
                    'batsman_on_strike_batting_style'
                ][0].lower().strip().replace(" ", "_"),
            metric= rows['metrics'],
            pitch_color='#c9a777',
            # title_text=rows['alias'],
            agg_func=rows['agg_func'],
            MAX_THRESHOLD=rows['max_threshold']
            # heatmap_number = i,
        )

        st.plotly_chart(
            heatmap_fig, # type: ignore
            width = 'content',
            key = f'heatmap_{rows["metrics"]}_fig'
        )



#### ----- Field wise analysis ---- ####

        
filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    available_lines = list(team_batting_df_bbb['line'].dropna().unique())
    selected_lines = st.multiselect(
        "Filter Line",
        options=available_lines,
        default=available_lines,
        key="bowling_wagon_wheel_line_filter"
    )

with filter_col2:
    available_lengths = list(team_batting_df_bbb['length'].dropna().unique())
    selected_lengths = st.multiselect(
        "Filter Length",
        options=available_lengths,
        default=available_lengths,
        key="bowling_wagon_wheel_length_filter"
    )

with filter_col3:
    available_shots = list(team_batting_df_bbb['shot'].dropna().unique())
    selected_shots = st.multiselect(
        "Filter Shots",
        options = available_shots,
        default = available_shots,
        key = "bowling_shots_wagon_wheel"
    )


filtered_df = team_batting_df_bbb.copy()

if selected_lines and 'line' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['line'].isin(selected_lines)].reset_index(drop = True)

if selected_lengths and 'length' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['length'].isin(selected_lengths)].reset_index(drop = True)

if selected_shots and 'shot' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['shot'].isin(selected_shots)].reset_index(drop = True)

# st.dataframe(filtered_df) 

fig = plot_player_field_partitions_with_runs(
    # ground_fig=fig,
    ground_angles_df=ground_angles_df,
    master_df=filtered_df,
    player_name=batsman_choice,
    radius = 80.0,
    player_in_question='batsman',
    batting_style= filtered_df['batsman_on_strike_batting_style'][0].lower().strip().replace(" ", "_"),

)



st.plotly_chart(fig)


# with cols[1]:
#     st.plotly_chart(spin_fig, width= 'stretch', key = 'chart2')

st.subheader("Expected Runs and Wickets based on selected features")

batting_action_features = st.multiselect(
    'Select features for the predective analysis to run',
    options= [
            'bowler_bowling_style',
            'line', 
            'length', 
            'variation',
            'bowler_angle'
        ],
    default=['line', 'length'],
    key = 'select_batting_action_features'
)



if st.button(
    'Run Predictive Analysis',
    key = 'pred_analysis_btn',
    type='primary'
):
    
    st.session_state.show_predictive_analysis = True
    st.rerun()


if 'show_predictive_analysis' in st.session_state and (st.session_state.show_predictive_analysis == True):


        
    ### Batting analysis Code working and results satisfactory

    batting_context_features = [
        # 'event_occuring','runs_needed','current_score',
        'innings', 'batsman_on_strike_fn', 'phase', 'variation', 'body_weight', 
        'current_run_rate', 'current_wickets', 'required_run_rate_before_delivery', 
        
        # 'target', 
        # 'partnership_runs', 'batsman_nic_balls_counter', 'balls_remaining_before_delivery', 
        'last_10_balls_runs_vs_bow_team', 'last_10_balls_dots_vs_bow_team', 'last_30_balls_wickets_vs_bow_team',
        'last_10_balls_wickets_vs_bat_team', 'last_10_balls_boundaries_vs_bow_team','last_30_balls_dots_vs_bow_team',


        # 'prev_1_balls_line_faced_by_batsman','prev_2_balls_line_faced_by_batsman','prev_3_balls_line_faced_by_batsman',
        # 'prev_4_balls_line_faced_by_batsman','prev_5_balls_line_faced_by_batsman', 'prev_6_balls_line_faced_by_batsman',

        # 'prev_1_balls_length_faced_by_batsman','prev_2_balls_length_faced_by_batsman',
        # 'prev_3_balls_length_faced_by_batsman','prev_4_balls_length_faced_by_batsman',
        # 'prev_5_balls_length_faced_by_batsman','prev_6_balls_length_faced_by_batsman',

        # 'prev_1_balls_shot_by_batsman','prev_2_balls_shot_by_batsman',
        # 'prev_3_balls_shot_by_batsman','prev_4_balls_shot_by_batsman',
        # 'prev_5_balls_shot_by_batsman','prev_6_balls_shot_by_batsman'
    ]


    # X_cols = batting_context_features + batting_action_features

    (
        # scenarios_output_df,
    label_encoders,
    runs_model,
    wickets_model) = cached_run_wickets_runs_tactical_simulations(
        input_df = master_df,
        params = model_params,
        context_features=batting_context_features,
        action_features= batting_action_features,
        batsman_in_question = batsman_choice
    )



    (
        scenario_df,
        shot_scenario_df,
        shot_label_encoders,
        shot_model) = cached_run_shot_predictor_simulations(
        input_df= master_df,
        context_features=batting_context_features,
        action_features=batting_action_features,
        params=model_params,
        batsman_in_question= batsman_choice
    )

    # st.write('Step A: Shot predictor/probability')
    # st.dataframe(scenario_df)

    (
        shot_breakdown_df, 
        delivery_expectation, 
        final_scenario_df
    ) = cached_run_shot_weighted_outcomes( # type: ignore
        input_df = team_batting_df_bbb,
        shot_scenarios_df = shot_scenario_df,
        _runs_model=runs_model,
        _wickets_model= wickets_model,
        _label_encoders=shot_label_encoders,
        context_features = batting_context_features,
        action_features = batting_action_features,
    )

    with st.expander("Detailed Analysis Results"):


        _,_,colp = st.columns(3)

        with colp:

            phase_chooser = st.segmented_control(
                "Select phase for Results",
                options = master_df['phase'].unique(),
                width = 'stretch',
                selection_mode = 'single',
                default = phase_select[0], 
                key = 'phase_selector_heatmap'
            )

            innings_toggle = st.toggle(
                "View by Innings (Off - 1st Innings)",
                key = 'innings_Toggle'          
            )

            innings_number = [1] if not innings_toggle else [2]

        # # profile_matrix = final_scenario_df.groupby(['phase'] + batting_action_features).agg( # type: ignore
        # #     number_of_scenarios_analysed = ('line', 'count'),
        # #     # typical_runs=('exp_runs', 'median'),
        # #     total_runs=('runs_per_ball', 'sum'),
        # #     # average_runs=('weighted_exp_runs', 'mean'),
        # #     # runs_volatility=('weighted_exp_runs', 'std'),
        # #     max_damage_ceiling=('runs_per_ball', 'max'),
        # #     high_pressure_runs_floor=('runs_per_ball', lambda x: x.quantile(0.90)),
            
        # #     # Wicket Probability Aggregations
        # #     typical_wicket_prob=('total_wickets', 'median'),
        # #     average_wicket_prob=('total_wickets', 'mean'),
        # #     total_wicket_opportunities=('total_wickets', 'sum')
        # # ).reset_index()

        # profile_matrix = final_scenario_df.loc[
        #     final_scenario_df['phase'].isin([phase_chooser]) &
        #     final_scenario_df['innings'].isin(innings_number)
        # ].reset_index(drop = True)

        # st.dataframe(shot_breakdown_df)
        # st.dataframe(delivery_expectation)
        # st.dataframe(profile_matrix)

        # '''START BY MATCHING SHOT BREAKDOWN AND PROFILE MATRIX - Correct input dataset'''
        # # profile_matrix['sr'] = (profile_matrix['total_runs'] / profile_matrix['number_of_scenarios_analysed'] )* 100
        # profile_matrix['sr'] = profile_matrix['runs_per_ball'] * 100
        # profile_matrix['batting_avg'] = profile_matrix['runs_per_ball'] / profile_matrix['wickets_per_ball']
        # profile_matrix['balls_per_wicket'] = 1/profile_matrix['wickets_per_ball']


                                
        # # profile_matrix['exp_wkts_per_100_balls'] = (profile_matrix['total_wicket_opportunities'] / profile_matrix['number_of_scenarios_analysed'] )* 100
        # # profile_matrix['balls_per_wicket'] = (
        # #             profile_matrix['number_of_scenarios_analysed']
        # #                 /profile_matrix['total_wicket_opportunities']
        # #         )


        # # profile_matrix = profile_matrix[
        # #     profile_matrix['phase'].isin(phase_select)
        # # ]


        # # if 'bowler_bowling_style' in bowling_action_selector:
        # #     profile_matrix = profile_matrix[
        # #     (profile_matrix['bowler_bowling_style'].isin(bowling_action_selector))
        # # ]



        # predictive_heatmap_df = pd.DataFrame({
        #     'labels' : [
        #         'Runs per Ball', 
        #         # 'Projected Runs per 100 Balls', 
        #         # 'High Pressure Runs', 
        #         # "Maximum Runs of a Line Length", 
        #         'Batting Averages',
        #         'Wicket probability ',
        #     ],
        #     'metrics' : [
        #         'runs_per_ball', 
        #         # 'sr', 
        #         # 'high_pressure_runs_floor', 
        #         # 'max_damage_ceiling', 
        #         'batting_avg',
        #         'wickets_per_ball',
        #     ],
        #     'agg_func' : [
        #         'sum', 
        #         # 'Mean', 
        #         # 'sum', 
        #         # 'sum', 
        #         'mean',
        #         'mean'
        #     ],
        #     "max_threshold" : [
        #         'max',
        #         'max',
        #         'max',
        #     ]
        # })

        # heatmap_metrics2 = st.multiselect(
        #     'Select Metrics to Visualize',
        #     options= predictive_heatmap_df['labels'].unique(),
        #     default= predictive_heatmap_df['labels'].unique(),
        #     max_selections= 5,
        #     key = 'select_metrics_to_visualize_heatmap2'
        # )

        # n_cols = len(heatmap_metrics2)
        # st.write('')

        # st.markdown(
        #     f"""
        #     <div style="text-align: center;
        #     font-size : 25px;">
        #         <strong> Per-ball Expected Metrics considering all shots played by {batsman_choice} for each Line and Length  </strong>
        #     </div>
        #     """,
        #     unsafe_allow_html=True
        # )
        # st.write('')
        # st.write('')
        # st.write('')


        # if len(heatmap_metrics2) > 0:

        #     colz = st.columns(n_cols)


        #     for i, rows in predictive_heatmap_df[predictive_heatmap_df['labels'].isin(heatmap_metrics2)].reset_index(drop = True).iterrows():

        #         with colz[i]:
        #             # st.text(rows['labels'])
        #             st.markdown(
        #                 f"""
        #                 <div style="text-align: center;
        #                 font-size : 20px;">
        #                     <strong> {rows['labels']}  </strong>
        #                 </div>
        #                 """,
        #                 unsafe_allow_html=True
        #             )
        #             st.plotly_chart(
        #                 plot_batsman_pitch_heatmap(
        #                     profile_matrix,
        #                     pitch_coord_df,
        #                     batsman_name= batsman_choice,
        #                     batting_style= team_batting_df_bbb['batsman_on_strike_batting_style'][0].lower().strip().replace(" ", "_"),
        #                     metric = rows['metrics'],
        #                     agg_func = rows['agg_func'],
        #                     pitch_color = '#c9a777',
        #                     MAX_THRESHOLD= rows['max_threshold']
        #                     # heatmap_number = i,
        #                     # title_text=rows['labels']
        #                 ),
        #                 key = f'exp_runs_map_{i+100}'
        #             )


        #     st.write('---')
        #     st.write('')


            
        if delivery_expectation is not None:

            delivery_expectation_by_phase = delivery_expectation.loc[
                (delivery_expectation['phase'].isin([phase_chooser])) &
                (delivery_expectation['innings'].isin(innings_number))
            ].reset_index(drop = True)

            predictive_heatmap_df_2 = pd.DataFrame({
                'labels' : [
                    'Expected Runs', 
                    '',
                    'Wicket Probabilities'
                    # 'High Pressure Runs', 
                    # 'Typical Runs', 
                    # "Maximum Runs of a Line Length", 
                    # 'Total Wickets in 100 balls'
                ], 
                'metrics' : [
                    'runs_scored', 
                    # 'batter_exp_runs', 
                    '', 
                    'batter_wicket_prob',                    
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

                'max_threshold' : [
                    'max',
                    '',
                    'max'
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
                    <strong> Expected per-ball Metrics considering best shot played by {batsman_choice} for each Line and Length  </strong>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.write('')
            st.write('')
            st.write('')
            colz = st.columns([1,2,1])
        
        
            for i, rows in predictive_heatmap_df_2.iterrows():
        
                with colz[i]:
                    if i % 2 == 0:
                        st.text(rows['labels'])
                        st.plotly_chart(
                            plot_batsman_pitch_heatmap(
                                delivery_expectation_by_phase,
                                pitch_coord_df,
                                batsman_name= batsman_choice,
                                batting_style= team_batting_df_bbb[
                                        'batsman_on_strike_batting_style'
                                    ][0].lower().strip().replace(" ", "_"),
                                metric = rows['metrics'],
                                agg_func = rows['agg_func'],
                                pitch_color = '#c9a777',
                                MAX_THRESHOLD= rows['max_threshold']
                                # title_text=rows['labels']

                            ),
                            key = f'exp_runs_map_{i}'
                        )
                    else:

                        st.markdown("**Most Probable Shots by Line Length and Phase**")
                        exp_values_table = (
                            GT(
                                delivery_expectation_by_phase[[
                                'phase',
                                'line',
                                'length',
                                'highest_prob_shot',
                                'highest_shot_probability',
                                # 'batter_exp_runs',
                                # 'batter_wicket_prob'
                            ]].round(2).rename(
                                    columns = {
                                        'phase' : "Phase",
                                        'line' : "Line",
                                        'length' : "Length",
                                        'highest_prob_shot' : "Best Shot",
                                        'highest_shot_probability' : 'Shot Prob',
                                        # 'batter_exp_runs' : 'Runs per Ball',
                                        # 'batter_wicket_prob' : 'Wicket Prob'
                                    }
                                )
                            )
                            .tab_header(
                                # title=f"{batsman_choice} **Expected Runs and Wicket Probabilities off Most Probable Shots**", 
                                title=" ", 
                                subtitle = f"By different Lines, Lengths and {', '.join(phase_chooser).split(' ')[0]} "
                            )
                            .tab_stub(
                                # rowname_col="body_weight", 
                                groupname_col="Phase"
                            )
                            # .cols_hide(columns="region")
                        )

                        # great_tables(exp_values_table)

                        st.dataframe(
                            delivery_expectation_by_phase[[
                            'phase',
                            'line',
                            'length',
                            'highest_prob_shot',
                            'highest_shot_probability',
                            # 'batter_exp_runs',
                            # 'batter_wicket_prob'
                            ]].round(2).rename(
                                columns = {
                                    'phase' : "Phase",
                                    'line' : "Line",
                                    'length' : "Length",
                                    'highest_prob_shot' : "Best Shot",
                                    'highest_shot_probability' : 'Shot Prob',
                                    # 'batter_exp_runs' : 'Runs per Ball',
                                    # 'batter_wicket_prob' : 'Wicket Prob'
                                }
                            ),
                            hide_index = True,
                            width = 'stretch',
                        )
        else:

            st.info("Phase and Innings columns not Included in the model calcularion. Please check the input data and try again.")


        # else :

        #     st.error("Please select metrics from the dropdown to continue}")






import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from streamlit_extras.metric_cards import style_metric_cards

# from reports.home import load_css # type: ignore
from utils.utils import *


st.set_page_config(
    "Team Analysis",
    page_icon = "🏏",
    initial_sidebar_state= 'expanded',
    layout='wide'
)


master_df = st.session_state.master_df.copy()
selected_team = st.session_state.get("selected_team")
team_color_df = st.session_state.get('team_color_df')




def load_css(css_file: str = "main.css"):
    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css('./assets/main.css')

with st.sidebar:

    chosen_team = st.selectbox(
        "Your Team",
        options = master_df['batting_team'].unique(),
        index = list(master_df['batting_team'].unique()).index(selected_team),
        key = 'chosen_team',
    )

    st.session_state.selected_team = chosen_team
    
    phase_selected = st.multiselect(
        "Game phase",
        options = list(master_df['phase'].unique()),
        default = [master_df['phase'].unique()[0]],
        key = 'selected_phase',
    )

    # opposition = master_df['batting_team'].where(
    #     master_df['bowling_team'].eq(selected_team),
    #     master_df['bowling_team']
    # )


    master_df['unq_match_id'] =(
        # 'No ' 
        # + team_batting_df_bbb['match_id'].str.partition("_")[0]
        selected_team
        + " v/s "
        + master_df['batting_team'].where(
            master_df['bowling_team'].eq(selected_team),
            master_df['bowling_team']
        )
        + " At "
        + master_df['venue']
    )

    team_batting_df_bbb = master_df.query('batting_team == @selected_team').reset_index(drop = True).copy()
    team_bowling_df_bbb = master_df.query('bowling_team == @selected_team').reset_index(drop = True).copy()

    match_choice = st.multiselect(
        "Choose the matches you want Analyze",
        options = list(team_batting_df_bbb['unq_match_id'].unique()),
        default = list(team_batting_df_bbb['unq_match_id'].unique()),
        key = 'match_choice'
    )


    st.info(f"{selected_team} Bat 1st Innings: {len(team_batting_df_bbb.loc[team_batting_df_bbb['innings'] == 1].groupby(['match_id']))} out of {len(team_batting_df_bbb.groupby('match_id'))} Matches")

   
# st.write(team_bowling_df_bbb)

team_batting_df_bbb = team_batting_df_bbb.loc[
    # (team_batting_df_bbb['phase'].isin(phase_selected)) &
    (team_batting_df_bbb['unq_match_id'].isin(match_choice))
].reset_index()

team_bowling_df_bbb = team_bowling_df_bbb.loc[
    # (team_bowling_df_bbb['phase'].isin(phase_selected)) &
    (team_bowling_df_bbb['unq_match_id'].isin(match_choice))
].reset_index()


phase_wise_batsman_stats_df = get_batting_profile(
    team_batting_df_bbb,
    ['batting_team', 'batsman_on_strike_fn', 'phase']
)

overall_batsman_stats_df = get_batting_profile(
    team_batting_df_bbb,
    ['batting_team', 'batsman_on_strike_fn']
)


all_teams_batting_df = get_batting_profile(
    master_df,
    ['phase']
)
team_batting_df = get_batting_profile(
    team_batting_df_bbb,
    ['batting_team', 'phase']
)

overall_bowler_stats_df = get_bowling_profile(
    team_bowling_df_bbb,
    ['bowling_team', 'bowler_fn']
)

phase_wise_bowler_stats_df = get_bowling_profile(
    team_bowling_df_bbb,
    ['bowling_team', 'bowler_fn', 'phase']
)


team_bowling_df = get_bowling_profile(
    team_bowling_df_bbb,
    ['bowling_team', 'phase']
)

all_teams_bowling_df = get_bowling_profile(
    master_df,
    ['phase']
)


### KPIs

# Batting KPIs : balls per boundary, dismissal rate, dot %, run rate, batsman avg strike rate

# st.dataframe(all_teams_batting_df)
# st.dataframe(team_batting_df)

# st.dataframe(phase_wise_batsman_stats_df)
tab1, tab2 = st.tabs(['Team Batting Stats', "Team Bowling Stats"])

if chosen_team is not None and chosen_team in master_df['batting_team'].unique():
    with tab1:

        # st.dataframe(overall_batsman_stats_df)
        ### Overall batsman stats kpis : runs, fours, sixes, overall strike rate
        batsman_stats_kpis = pd.DataFrame({
            'kpis' : ['runs', 'fours', 'sixes', 'bat_overall_sr'],
            'alias' : ['Most Runs', 'Most 4s', ' Most 6s', 'Highest Strike Rate'],
            'agg_func' : ['max', 'max', 'max', 'max'],
            # 'delta_value' : ['normal', 'normal', 'normal', 'normal']
        })

        primary_color = team_color_df.loc[
                team_color_df['team_name'] == selected_team, 'primary_color'
            ].reset_index(drop = True).iloc[0]

        secondary_color = team_color_df.loc[
                team_color_df['team_name'] == selected_team, 'secondary_color'
            ].reset_index(drop = True).iloc[0]
        
        cols0 = st.columns(len(batsman_stats_kpis))
        for i, row in batsman_stats_kpis.iterrows():


            with cols0[i]: # type: ignore
                # st.markdown(f"**Season - {row['alias']}**")
                st.markdown(
                        f"""
                        <div style="text-align: center;
                        font-size : 20px;">
                            <strong>Season - {row['alias']}</strong>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                st.metric(
                    label = overall_batsman_stats_df.loc[
                        overall_batsman_stats_df[row['kpis']] == overall_batsman_stats_df[row['kpis']].agg(row['agg_func']),
                        'batsman_on_strike_fn'
                    ].iloc[0],# type: ignore
                    value = overall_batsman_stats_df[row['kpis']].max(), # type: ignore
                )

                st.markdown(
                        f"""
                        <div style="
                        text-align: center;
                        font-size : 20px;">
                            <strong>Phase - {row['alias']}</strong>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                st.dataframe(
                    phase_wise_batsman_stats_df[
                        phase_wise_batsman_stats_df['phase'].isin(phase_selected)
                    ][['batsman_on_strike_fn', row['kpis']]]
                    # groupby('batsman_on_strike_fn').agg(
                    #     row['kpis'] = (row['kpis'], 'sum')
                    # )
                    .sort_values(by = row['kpis'], ascending = False)\
                    .rename(columns = {
                        'batsman_on_strike_fn' : "Batsman Name",
                        row['kpis'] : row['alias']
                    }).head(5),
                    hide_index=True
                ) # type: ignore

        style_metric_cards(
            background_color = "#2d2d2d",
            # background_color = primary_color,
            border_radius_px = 10,
            border_size_px=3,
            border_left_color = primary_color,
            box_shadow = True
        )


        batting_kpis_delta = pd.DataFrame({
            'kpis' : [
                'balls_per_boundary', 
                'dismissal_rate', 
                'dot_ball_pct', 
                'run_rate'
            ],

            'alias' : [
                'Balls per Boundary', 
                'Dismissal Rate (Balls/Wicket)', 
                'Dot Ball %', 
                'Run Rate'
            ],
            'delta_value' : [
                'inverse', 
                'normal', 
                'inverse', 
                'normal'
            ]
        })


        cols = st.columns(
            len(batting_kpis_delta), 
            # gap = 'xxlarge'
        )

        for i, row in batting_kpis_delta.iterrows():
            kpi = row['kpis']
            label = row['alias']

            with cols[i]: # type: ignore

                team_value = team_batting_df.loc[
                    (team_batting_df["batting_team"] == chosen_team) & (team_batting_df["phase"].isin(phase_selected)),
                    kpi
                ].iloc[0] # type: ignore

                phase_avg = all_teams_batting_df.loc[
                    all_teams_batting_df["phase"].isin(phase_selected),
                    kpi
                ].iloc[0]

                st.metric(
                    label=label,
                    value=round(team_value, 2),
                    delta=round(team_value - phase_avg, 2),
                    delta_color = row['delta_value'],
                    width = 'stretch',
                    # border = True
                )
                # metric_card(
                #     label=label,
                #     value=round(team_value, 2),
                #     delta=round(team_value - phase_avg, 2),
                #     higher_is_better = row['delta_value'],
                # )




        # fig2 = px.bar(
        #     run_rate_graph_df,
        #     x = 'overs_floor',
        #     y = 'run_rate',
        #     # markers=True,
        #     color = 'innings',
        # )


        run_rate_df = master_df.groupby(
                    ['innings','batting_team', 'overs_floor']).agg(
                        crr = ('current_run_rate', 'mean'),
                ).reset_index()

        # """
        # try making the backgroundColor change acc to team from config.toml and set metric card 
        #     background color as black and text as primary logo color of the team.

        #     Take screenshots
        # """

        phase_color_map = {
            "Powerplay phase":lighten_color(primary_color, 0.85),
            "Middle phase": lighten_color(primary_color, 0.55),
            "Death phase":  primary_color,
        }



        with st.container(
            # border = True,
            key = 'partnerships'
        ):
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(
                    plot_partnership_runs(
                        team_batting_df_bbb,
                        selected_team=chosen_team,
                        color_map=phase_color_map,
                        innings=[1],
                        secondary_color=secondary_color,
                        title = 'Partnership Runs by wickets over season in 1st Innings',
                        bar_color = primary_color
                    ),
                    width = 'stretch',
                    key = 'partnership_plot_1'
                )

            with col2:
                st.plotly_chart(
                    plot_partnership_runs(
                        team_batting_df_bbb,
                        selected_team=chosen_team,
                        color_map=phase_color_map,
                        secondary_color=secondary_color,
                        innings=[2],
                        bar_color = primary_color,
                        title = 'Partnership Runs by wickets over season in 2nd Innings'
                    ),
                    width = 'stretch',
                    key = 'partnership_plot_2'
                )


        with st.container(
            # border = True,
            key = 'run-rates'
        ):
            coll1,coll2 = st.columns(2)
            
            with coll1:
                st.plotly_chart(
                    plot_team_run_rate_comparison(
                        run_rate_df,
                        selected_team=chosen_team,
                        innings=[1],
                        highlight_color= primary_color,
                        # grayscale_color=secondary_color,
                        secondary_color=secondary_color,
                        color_map_df=team_color_df,
                        title= f"Comparison of Average Run Rate maintained at end of each over for 1st Innings"
                    ),
                    width = 'stretch',
                    key = 'run_rate1'
                )

            with coll2:
                st.plotly_chart(
                    plot_team_run_rate_comparison(
                        run_rate_df,
                        selected_team=chosen_team,
                        innings=[2],
                        color_map_df=team_color_df,
                        secondary_color=secondary_color,
                        # grayscale_color=secondary_color,
                        highlight_color= primary_color,
                        title= f"Comparison of Average Run Rate maintained at end of each over for 2nd Innings"
                    ),
                    width = 'stretch',
                    key = 'run_rate2'
                )    


    with tab2:

        bowling_stat_kpis_df = pd.DataFrame({
            'kpis' : [
                'wickets', 
                'dot_balls', 
                'overall_eco', 
                'bowl_overall_sr', 
                # 'bowl_overall_avg'
            ],
            'alias' : [
                'Most Wickets', 
                'Highest Dot Balls', 
                'Best Economy', 
                'Best Strike Rate', 
                # 'Best Average'
            ],

            'agg_func' : [
                'max', 
                'max', 
                'min', 
                'min', 
                # 'min'
            ],
            'sort_val' : [
                False, 
                False, 
                True, 
                True, 
                # True
            ]
        })


        cols1 = st.columns(len(bowling_stat_kpis_df))
        for i, row in bowling_stat_kpis_df.iterrows():

            with cols1[i]: # type: ignore
                st.markdown(
                        f"""
                        <div style="text-align: center;
                        font-size : 20px;">
                            <strong>Season - {row['alias']}</strong>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )            
                st.metric(
                    # label = row['alias'],
                    label = overall_bowler_stats_df.loc[
                        overall_bowler_stats_df[row['kpis']] == overall_bowler_stats_df[row['kpis']].agg(row['agg_func']),
                        'bowler_fn'
                    ].iloc[0],# type: ignore
                    value = overall_bowler_stats_df[row['kpis']].agg(row['agg_func']), # type: ignore
                    # delta =  - 0, # type: ignore

                    # delta_color = 'off',
                    # delta_arrow = 'off'
                )
        
        # for i,row in bowling_stat_kpis_df.iterrows():
                st.markdown(
                    f"""
                    <div style="
                    text-align: center;
                    font-size : 20px;">
                        <strong>Phase - {row['alias']}</strong>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.dataframe(
                    phase_wise_bowler_stats_df[
                        phase_wise_bowler_stats_df['phase'].isin(phase_selected)
                    ][['bowler_fn', row['kpis']]].sort_values(by = row['kpis'], ascending = row['sort_val'])\
                    .rename(columns = {
                        'bowler_fn' : "Bowler Name",
                        row['kpis'] : row['alias']
                    }).head(5),
                    hide_index=True
                ) 

        
        # Bowling KPIs : boundary conc rate, dots %, economy rate, strike rate
        bowling_kpis_delta = pd.DataFrame({
            'kpis' : ['balls_per_boundary_conc', 'dot_ball_pct', 'overall_eco', 'bowl_overall_sr'],
            'alias' : ['Balls per boundary conceded', 'Dot Ball %', 'Economy Rate', 'Strike Rate'],
            'delta_value' : ['normal', 'normal', 'inverse', 'inverse']
        })

        cols_bow = st.columns(len(bowling_kpis_delta))

        for i, row in bowling_kpis_delta.iterrows():
            kpi = row['kpis']
            label = row['alias']

            with cols_bow[i]: # type: ignore

                team_value = team_bowling_df.loc[
                    (team_bowling_df["bowling_team"] == chosen_team)
                    & (team_bowling_df["phase"].isin(phase_selected)) ,
                    kpi,
                ].iloc[0] # type: ignore

                phase_avg = all_teams_bowling_df.loc[
                    all_teams_bowling_df["phase"].isin(phase_selected),
                    kpi,
                ].iloc[0]

                st.metric(
                    label=label,
                    value=round(team_value, 2),
                    delta=round(team_value - phase_avg, 2),
                    delta_color = row['delta_value'],
                    width = 'stretch',
                )




        st.subheader(f'Overwise False Shots Induced by {selected_team} (Number to Right of bars - Wickets Taken)')

        col1, col2 = st.columns(2)
        with col1:

            st.plotly_chart(
                plot_false_shots_by_over(
                    team_bowling_df_bbb,
                    bar_color=primary_color,
                    color_map=phase_color_map,
                    secondary_color=secondary_color,
                    innings=[1],
                    # title = f'False Shots Induced by {selected_team} overwise through 1st Innings (Showing runs conceded)'
                    title = f'1st Innings'
                ),
                width = 'stretch',
                key = 'false_shot_plot_1'
            )


        with col2:
            st.plotly_chart(
                plot_false_shots_by_over(
                    team_bowling_df_bbb,
                    innings=[2],
                    bar_color=primary_color,
                    secondary_color=secondary_color,
                    color_map=phase_color_map,
                    # title = f'False Shots Induced by {selected_team} overwise through 2nd Innings (Showing runs conceded)'
                    title = '2nd Innings'
                ),
                width = 'stretch',
                key = 'false_shot_plot_2'
            )


    ############# 2 separate functions for false shot induced & Bowling metrics per over. Start from here
        _,_,_col3 = st.columns([2,2,1])
        with _col3:
            metric = st.selectbox(
                'Select Bowling Metric',
                options = [
                    'Bowling Average',
                    'Economy Rate',
                    'Bowling Strike-Rate',
                    'Dot Ball %'
                ],

                index = 0,
                key = 'bowling_metric_selectbox'
            )

        col1, col2 = st.columns(2)
        with col1:

            st.plotly_chart(
                plot_economy_rate_comparison(
                    master_df,
                    selected_team=selected_team,
                    highlight_color=primary_color,
                    secondary_color=secondary_color,
                    innings=[1],
                    metric=metric,
                    title = f'Overwise {metric} by {selected_team} through 1st Innings'
                ),
                width = 'stretch',
                key = 'eco_rate_1'
            )

        with col2:

            st.plotly_chart(
                plot_economy_rate_comparison(
                    master_df,
                    selected_team=selected_team,
                    highlight_color=primary_color,
                    secondary_color=secondary_color,
                    metric=metric,
                    innings=[2],
                    title = f'Overwise {metric} by {selected_team} through 2nd Innings'
                ),
                width = 'stretch',
                key = 'eco_rate2'
            )    


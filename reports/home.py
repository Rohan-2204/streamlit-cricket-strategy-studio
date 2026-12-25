import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px

from utils.utils import *

from streamlit_image_select import image_select
from streamlit_extras.card_selector import card_selector

# from features.master_data_feature_additiion import master_df
# from features.batter_profiles.batter_profile import batter_profile_df
# from features.bowler_profile.bowler_profile import bowler_profile_df
# from models.tactical_model import run_wickets_runs_tactical_simulations, run_shot_predictor_simulations


# from features.match_ups.match_ups import batters_scenario_df, bowlers_scenario_df, og_scenario_df_2, og_scenario_df_1

st.set_page_config(
    "Home",
    page_icon = "🏏",
    initial_sidebar_state= 'expanded',
    layout='wide'
)


def load_css(css_file: str = "main.css"):
    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css('./assets/main.css')

pitch_coordinates_df = pd.read_excel('data/raw/ipl_bbb_dataset_2026.xlsx', sheet_name = 'Pitch_coordinates')
ground_angles_df = pd.read_excel('data/raw/ipl_bbb_dataset_2026.xlsx', sheet_name = 'Ground_angles')

master_df = pd.read_csv('data/processed/master_df.csv')


# # master_df.to_csv("data/processed/master_df.csv", index = False)
# # master_df.to_excel("data/processed/master_df.xlsx", index = False)


if 'initialized' not in st.session_state:

    # st.session_state.master_df = master_df.copy()
    st.session_state.update({
        'initialized' : True,
        "master_df" : master_df.copy(),
        'selected_team' : None,
        # 'batter_profile_df' : batter_profile_df.copy(),
        # 'batter_profile_df2' : batter_profile_df2.copy(),
        # 'bowler_profile_df' : bowler_profile_df.copy(),
        "pitch_coord_df" : pitch_coordinates_df.copy(),
        'ground_angles_df' : ground_angles_df.copy(),
        'model_params' : {\
                'random_state' : 42,
                'n_estimators' : 1000,
                'force_row_wise': True,
                'is_unbalance': True,
                'learning_rate': 0.03,
                'num_leaves': 20,
                'max_depth': 5,
                'min_child_samples': 50,
                'colsample_bytree': 0.8,
                'subsample': 0.8
            },
        'bowling_type_map' : {
                'spin' : [
                        'Left Arm Wrist Spin',
                        'Right Arm Leg Spin',
                        'Left Arm Orthodox',
                        'Right Arm Off Spin',
                    ],
                'pace' : [
                        'Right Arm Fast Medium',
                        'Left Arm Medium',
                        'Left Arm Fast',
                        'Left Arm Fast Medium',
                        'Right Arm Medium',
                        'Right Arm Fast',
                    ]
            },
        'team_color_df' : pd.DataFrame({
                    'team_name' : [
                        'CSK', 'RCB', 'SRH', 'KKR', 'MI', 'PBKS', "DC", 'LSG', 'GT', 'RR'
                    ],
                    'primary_color' : [
                        '#FCCA06',  # CSK - Yellow
                        '#7c110b',  # RCB - Red
                        '#F26522',  # SRH - Orange
                        '#1b0b2f',  # KKR - Purple
                        '#004BA0',  # MI  - Blue
                        '#DD1D25',  # PBKS - Red
                        '#123674',  # DC  - Dark Blue/Navy
                        '#b3171a',  # LSG - Maroon
                        '#1B2133',  # GT  - Dark Navy
                        '#EA1A85'   # RR  - Pink
                    ],
                    'secondary_color': [
                        '#005CA8',  # CSK - Blue
                        '#212845',  # RCB - Dark navy Blue
                        '#000000',  # SRH - Black
                        '#d3ad5a',  # KKR - Gold
                        '#D4AF37',  # MI  - Gold
                        '#33619d',  # PBKS - Silver
                        '#ba110c',  # DC  - Red
                        '#281859',  # LSG - Red/Orange
                        '#E3B34C',  # GT  - Gold
                        '#29284a'   # RR  - Navy Blue
                    ],
                    'font_color': [
                        '#000000',  # CSK - Black text (best readability on yellow)
                        '#FFFFFF',  # RCB - White text
                        '#FFFFFF',  # SRH - White text
                        '#FFFFFF',  # KKR - White text
                        '#FFFFFF',  # MI  - White text
                        '#FFFFFF',  # PBKS - White text
                        '#FFFFFF',  # DC  - White text
                        '#FFFFFF',  # LSG - White text
                        '#FFFFFF',  # GT  - White text
                        '#000000'   # RR  - Black text
                    ]
                }
            ),
        }
    )


team_names = [t.lower() for t in list(master_df['batting_team'].dropna().unique())]


st.title("Tactics-helper Dashboard")
# st.subheader('Ball-by-Ball analysis to help teams plan against batters and bowlers in the IPL 2026 season.')



with st.container(border = True):

    st.info("Select your team to make the decisions for. \n The dashboard will choose this as your team and provide analysis accordingly. \n You can change your team in the Team analysis Page.")
   

    selected_team = image_select( 
        label=" ", 
        images= [f"assets/logos/{team}.png" for team in team_names], 
        captions = [t.upper() for t in team_names], 
        return_value = 'original', 
        use_container_width = False 
    )

    if st.button(
        'Confirm Team',
        type = 'primary',
        key = 'team_confirmation_btn'
    ):
        st.session_state.selected_team = os.path.splitext(os.path.basename(selected_team))[0].upper()
        st.switch_page("reports/team_analysis.py")







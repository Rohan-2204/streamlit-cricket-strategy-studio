import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import streamlit as st
import time

# 1. Feature Arrays Definitions


# --- HELPER FUNCTIONS (Kept Clean and Outside) ---

def get_label_encoders(df, X_cols):
    label_encoders = {}
    categorical_cols = df[X_cols].select_dtypes(include=['object']).columns

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    return label_encoders, categorical_cols


def run_fit_lgbm_regressor(
        input_x, 
        target, 
        params,
        test_size=0.2,
    ):
    X_train, X_test, y_train, y_test = train_test_split(
        input_x, target, test_size=test_size, random_state=42)
    model = lgb.LGBMRegressor(
        **params        
    )
    model.fit(X_train, y_train)
    return model


def run_fit_lgbm_classifier(
        input_x, 
        target, 
        params,
        objective = '', 
        test_size=0.2,
    ):
    X_train, X_test, y_train, y_test = train_test_split(
        input_x, target, 
        test_size=test_size, 
        random_state=42
        )
    model = lgb.LGBMClassifier(
        objective = objective, 
        **params        
    )
    model.fit(X_train, y_train)
    return model


# --- MASTER CONSOLIDATED EXECUTION FUNCTION ---

def run_wickets_runs_tactical_simulations(
    input_df,
    params,
    context_features=[],
    action_features=[],
    batsman_in_question = None,
    bowler_in_question= None,
    bowling_type_in_question = None
):
       
    """
    Cleans data, encodes features, trains dual LightGBM estimators, filters scenarios
    for the selected player(s), evaluates all possible delivery matchups, and returns
    the final decoded scenarios scoring matrix.
    """
    # Defensive programming block for target profiles
    if batsman_in_question == '' and bowler_in_question == '':
        raise ValueError("Please provide at least a batsman_in_question or bowler_in_question to run analysis.")
    
    # Copy dataset to avoid mutating the original global DataFrame state
    df = input_df.copy()
    df.fillna(0, inplace=True)
    
    # Process target variables
    df['is_wicket'] = df['wicket_counter'].apply(lambda x: 1 if x > 0 else 0)
    y_runs = df['runs_off_bat']
    y_wicket = df['is_wicket']
    
    # Fit & apply label encoders
    X_cols = context_features + action_features
    label_encoders, categorical_cols = get_label_encoders(df, X_cols)
    
    # Train the Machine Learning Core
    X = df[X_cols]
    runs_model = run_fit_lgbm_regressor(
        X, 
        y_runs, 
        params
    )
    wickets_model = run_fit_lgbm_classifier(
        X, 
        y_wicket, 
        params,
        objective= 'binary',
    )
    
    # Isolate rows belonging to the requested batter or bowler
    # We slice from the transformed df to ensure context values are correctly encoded

#     if batsman_in_question is not None:

#         if bowler_in_question is not None:

#             batsman_encoded_name = label_encoders[
#                     'batsman_on_strike_fn'
#                 ].transform([batsman_in_question])[0]

#             bowler_encoded_name = label_encoders[
#                     'bowler_fn'
#                 ].transform([bowler_in_question])[0]
#             # Note: If 'bowler_fn' isn't in X_cols categorical processing, encode manually or check string match"
#             match_state_df = df.loc[
#                 (df['bowler_fn'] == bowler_encoded_name) &
#                 (df['batsman_on_strike_fn'] == batsman_encoded_name)
#             ].reset_index(drop = True)
#             valid_prediction_rows = ['phase' , 'innings', 'batsman_on_strike_fn', 'bowler_fn'] + [x for x in action_features if x not in {'line','length','variation','bowler_angle'}]

#         elif bowling_type_in_question is not None:

#             batsman_encoded_name = label_encoders[
#                     'batsman_on_strike_fn'
#                 ].transform([batsman_in_question])[0]

#             bowling_type_encoded_name = label_encoders[
#                     'bowler_bowling_style'
#                 ].transform(bowling_type_in_question)[0]

#             match_state_df = df.loc[
#                     (df['bowler_bowling_style'].isin(bowling_type_encoded_name)) &
#                     (df['batsman_on_strike_fn'] == batsman_encoded_name)
#                 ].reset_index(drop = True)
#             valid_prediction_rows = ['phase' , 'innings', 'batsman_on_strike_fn', 'bowler_bowling_style'] + [x for x in action_features if x not in {'line','length','variation','bowler_angle'}]
    
#         else:
#             # Handle string encoding for lookup if the filter column was transformed
#             batsman_encoded_name = label_encoders[
#                     'batsman_on_strike_fn'
#                 ].transform([batsman_in_question])[0]

#             match_state_df = df.loc[
#                 df['batsman_on_strike_fn'] == batsman_encoded_name
#             ].reset_index(drop = True)

#             # valid_prediction_rows = ['phase' , 'innings', 'batsman_on_strike_fn']
#             valid_prediction_rows = ['phase', 'innings', 'batsman_on_strike_fn'] + [x for x in action_features if x not in {'line','length','variation','bowler_angle'}]
            
#     else:

#         bowler_encoded_name = label_encoders[
#                 'bowler_fn'
#             ].transform([bowler_in_question])[0]

#         match_state_df = df.loc[
#             df['bowler_fn'] == bowler_encoded_name
#         ].reset_index(drop = True)
#         valid_prediction_rows = ['phase' , 'innings', 'bowler_fn'] + [x for x in action_features if x not in {'line','length','variation','bowler_angle'}]


        
#     if len(match_state_df) == 0:
#         st.error(f"Warning: No historical entries discovered matching the request.")
#         return pd.DataFrame()
        
#     # Isolate only the context columns for the targeted matching moments
#     context_matrix = match_state_df[context_features].copy().reset_index(drop=True)
    
#     # Generate the action search space combinations from label encoders classes

#     action_df = match_state_df[action_features].drop_duplicates().reset_index(drop = True)

#     # Perform a vectorized cross-join to map every context delivery with every potential bowling strategy
#     # Adding a dummy key variable allows cross-joining across Pandas DataFrames efficiently
#     context_matrix['_key'] = 1
#     action_df['_key'] = 1
    
#     scenarios_df = pd.merge(context_matrix, action_df, on='_key').drop(columns=['_key']).reset_index(drop = True)


#     scenarios_less_df = scenarios_df.merge(
#     match_state_df[valid_prediction_rows].drop_duplicates(),
#     on=valid_prediction_rows,
#     how="inner"
# )
    
#     # Predict strategic outcomes
#     scenarios_less_df['exp_runs'] = runs_model.predict(scenarios_less_df[X_cols])
#     scenarios_less_df['wicket_prob'] = wickets_model.predict_proba(scenarios_less_df[X_cols])[:, 1] # type: ignore
    
#     # Decode categorical columns back to human-readable text strings
#     for col in categorical_cols:
#         if col in scenarios_less_df.columns:
#             scenarios_less_df[col] = label_encoders[col].inverse_transform(scenarios_less_df[col].astype(int))
            
    return (
        # scenarios_less_df,
        label_encoders,
        runs_model,
        wickets_model
    )


def get_scenarios_df(
    input_df,
    context_features,
    action_features
):
    """
    Generates a clean grid of (line, length) x (phase, innings) 
    paired with phase-level archetypal context (median for continuous, mode for categorical).
    """
    df = input_df.copy()
    
    required_cols = ['phase', 'innings', 'line', 'length']
    if not set(required_cols).issubset(df.columns):
        raise KeyError(f"Input DataFrame must contain all required columns: {required_cols}")

    grid_cols = ['line', 'length', 'phase', 'innings']

    # 1. Extract unique non-null values for each column into a dictionary using a loop
    unq_dict = {}
    for col in grid_cols:
        unq_dict[col] = df[col].dropna().unique()

    # 2 & 3. Build Cartesian Product Grid dynamically using the dictionary values
    grid_index = pd.MultiIndex.from_product(
        [unq_dict[col] for col in grid_cols],
        names=grid_cols
    )
    scenarios_grid = grid_index.to_frame().reset_index(drop=True)

    # 3. Compute Phase-Level Baseline Context Vectors (Median for numeric, Mode for categorical)
    context_records = []
    
    # Filter context features that actually exist in input_df (excluding spatial cols)
    clean_context_cols = [c for c in context_features if c in df.columns and c not in required_cols]

    for (p, i), group in df.groupby(['phase', 'innings']):
        row_context = {'phase': p, 'innings': i}
        
        for col in clean_context_cols:
            if pd.api.types.is_numeric_dtype(group[col]):
                # Continuous match state -> Median
                row_context[col] = group[col].median()
            else:
                # Categorical lags -> Mode (most frequent)
                mode_vals = group[col].mode()
                row_context[col] = mode_vals[0] if not mode_vals.empty else np.nan
                
        context_records.append(row_context)
        
    context_df = pd.DataFrame(context_records)


    # 4. Merge the Grid with the Archetypal Context Vector
    scenario_df = pd.merge(
        scenarios_grid, 
        context_df, 
        on=['phase', 'innings'], 
        how='left'
    )

    return scenario_df


    




def run_shot_predictor_simulations(
    input_df,
    # shot_model,              # Pre-trained multiclass LightGBM classifier
    # label_encoders,          # Trained encoders dict
    context_features=[],
    params = {},
    action_features=[],
    bowler_in_question=None,
    batsman_in_question = None,
    bowling_type_in_question =None
):
    """
    Corrected Step A Simulator:
    1. Generates unique evaluation scenarios for the selected bowler.
    2. Calculates probability distributions across ALL possible shot classes.
    3. Outputs a clean matrix ready for Step B weighting.
    """
    # if bowler_in_question == '':
    #     raise ValueError("Please provide a bowler_in_question to run analysis.")

    df = input_df.copy()

    x_cols = context_features + action_features
    label_encoders, categorical_cols = get_label_encoders(df,x_cols)

    X = df[x_cols]
    df.fillna(0, inplace = True)
    y_shot = df['shot']


    # encoded_name = label_encoders[decider_col].transform([player_or_bowling_type])[0]
    # match_state_df = df[df[decider_col]==encoded_name]
    # valid_prediction_rows = ['phase', 'innings', decider_col]


    if batsman_in_question is not None:

        if bowler_in_question is not None:

            batsman_encoded_name = label_encoders[
                    'batsman_on_strike_fn'
                ].transform([batsman_in_question])[0]

            bowler_encoded_name = label_encoders[
                    'bowler_fn'
                ].transform([bowler_in_question])[0]

            # Not9e: If 'bowler_fn' isn't in X_cols categorical processing, encode manually or check string match"
            match_state_df = df.loc[
                (df['bowler_fn'] == bowler_encoded_name) &
                (df['batsman_on_strike_fn'] == batsman_encoded_name)
            ].reset_index(drop = True)

        elif bowling_type_in_question is not None:

            batsman_encoded_name = label_encoders[
                    'batsman_on_strike_fn'
                ].transform([batsman_in_question])[0]

            bowling_type_encoded_name = label_encoders[
                    'bowler_bowling_style'
                ].transform(bowling_type_in_question)[0]

            match_state_df = df.loc[
                    (df['bowler_bowling_style'].isin(bowling_type_encoded_name)) &
                    (df['batsman_on_strike_fn'] == batsman_encoded_name)
                ].reset_index(drop = True)
    
        else:
            # Handle string encoding for lookup if the filter column was transformed
            batsman_encoded_name = label_encoders[
                    'batsman_on_strike_fn'
                ].transform([batsman_in_question])[0]

            match_state_df = df.loc[
                df['batsman_on_strike_fn'] == batsman_encoded_name
            ].reset_index(drop = True)

            # valid_prediction_rows = ['phase' , 'innings', 'batsman_on_strike_fn']
            
    else:


        bowler_encoded_name = label_encoders[
                'bowler_fn'
            ].transform([bowler_in_question])[0]

        match_state_df = df.loc[
            df['bowler_fn'] == bowler_encoded_name
        ].reset_index(drop = True)



    shot_model = run_fit_lgbm_classifier(
            X, 
            y_shot,
            params,
            objective='multiclass'
        )
    

    if len(match_state_df) == 0:
        return pd.DataFrame()

    # 2. Build CLEAN, non-duplicate scenario search space
    # Drop duplicates across context + actions to avoid repeated predictions

    # scenarios_df = match_state_df[x_cols].drop_duplicates().reset_index(drop=True)

    scenarios_df = get_scenarios_df(
        df,
        # df[df['batsman_on_strike_fn'] == batsman_in_question][x_cols].reset_index(drop = True),
        context_features,
        action_features
    )

    scenarios_df['batsman_on_strike_fn'] = batsman_encoded_name

    # scenarios_df = match_state_df[
    #     action_features + ['phase', 'innings']
    # ].drop_duplicates().reset_index(drop=True)


    # 3. Get Full Multiclass Probabilities (N_samples x N_shots)
    raw_probs = shot_model.predict_proba(scenarios_df[        
        # action_features + ['phase', 'innings']
        x_cols
    ]) 
    shot_classes = shot_model.classes_                     
    expanded_rows = []
    
    for idx, row in scenarios_df.iterrows():
        base_dict = row.to_dict()
        for shot_class_idx, shot_prob in enumerate(raw_probs[idx]): # type: ignore
            row_entry = base_dict.copy()
            row_entry['shot_class'] = shot_classes[shot_class_idx]
            row_entry['exp_shot_prob'] = shot_prob
            expanded_rows.append(row_entry)

    expanded_scenarios_df = pd.DataFrame(expanded_rows)

    # 5. Decode categorical columns back to human-readable strings
    for col in expanded_scenarios_df.columns:
        if col in label_encoders:
            expanded_scenarios_df[col] = label_encoders[col].inverse_transform(
                expanded_scenarios_df[col].astype(int)
            )

    for col in scenarios_df.columns:
        if col in label_encoders:
            scenarios_df[col] = label_encoders[col].inverse_transform(
                scenarios_df[col].astype(int)
            )
            
    # Decode shot_class column to human-readable shot names
    if 'shot' in label_encoders:
        expanded_scenarios_df['exp_shot'] = label_encoders['shot'].inverse_transform(
            expanded_scenarios_df['shot_class'].astype(int)
        )
    else:
        expanded_scenarios_df['exp_shot'] = expanded_scenarios_df['shot_class']

    return  (
        scenarios_df,
        expanded_scenarios_df,
        label_encoders,
        shot_model
    )




def get_exp_runs_weightages(
    input_df,
    granular_shot_breakdown,
    groupby_cols=['line', 'length', 'phase', 'innings']
):
    """
    Computes both Joint and Conditional delivery weights and scales 
    expected runs for Batter Profile (Joint) and Match-Up (Conditional) analysis.
    """
    total_dataset_balls = len(input_df)
    
    # 1. Count balls per (line, length, phase, innings) combination
    zone_counts = (
        input_df.groupby(groupby_cols)
        .size()
        .reset_index(name='ball_count')
    )

    # 2. Compute Total Joint Weight: P(Line, Length, Phase, Innings)
    zone_counts['delivery_weight'] = zone_counts['ball_count'] / total_dataset_balls

    # 3. Count total balls per (Phase, Innings) slice
    phase_counts = (
        input_df.groupby(['phase', 'innings'])
        .size()
        .reset_index(name='total_phase_balls')
    )

    # 4. Compute Conditional Weight: P(Line, Length | Phase, Innings)
    zone_counts = zone_counts.merge(phase_counts, on=['phase', 'innings'], how='left')
    zone_counts['cond_delivery_weight'] = zone_counts['ball_count'] / zone_counts['total_phase_balls']

    # 5. Merge both weights into the granular shot breakdown matrix
    merged_breakdown = granular_shot_breakdown.merge(
        zone_counts[groupby_cols + ['ball_count', 'delivery_weight', 'cond_delivery_weight']],
        on=groupby_cols,
        how='left'
    )

    # 6. Fill unobserved pitch/phase combinations with 0
    merged_breakdown['delivery_weight'] = merged_breakdown['delivery_weight'].fillna(0)
    merged_breakdown['cond_delivery_weight'] = merged_breakdown['cond_delivery_weight'].fillna(0)
    merged_breakdown['ball_count'] = merged_breakdown['ball_count'].fillna(0)

    # 7. Scale Expected Runs for both analytical views
    # Total Batter Profile View (Volume Contribution across Dataset)
    merged_breakdown['context_scaled_exp_runs'] = (
        merged_breakdown['weighted_exp_runs'] * merged_breakdown['delivery_weight']
    )
    
    # Tactical Match-Up View (Per-Ball Expectation within Phase)
    merged_breakdown['phasewise_scaled_exp_runs'] = (
        merged_breakdown['weighted_exp_runs'] * merged_breakdown['cond_delivery_weight']
    )

    merged_breakdown['context_scaled_exp_wickets'] = (
        merged_breakdown['weighted_wicket_prob'] * merged_breakdown['delivery_weight']
    )

    merged_breakdown['phasewise_scaled_exp_wickets'] = (
        merged_breakdown['weighted_wicket_prob'] * merged_breakdown['cond_delivery_weight']
    )

    return merged_breakdown








def run_shot_weighted_outcomes(
    input_df,
    shot_scenarios_df,       # Output matrix from Step A (already contains P(Shot))
    runs_model,              # Pre-trained LightGBM Regressor
    wickets_model,           # Pre-trained LightGBM Classifier
    label_encoders,          # Trained LabelEncoders dict
    context_features=[],
    action_features=[]
):
    """
    High-performance Step B Simulator:
    Evaluates pre-computed scenarios directly without re-training models or cross-joining.
    """
    if shot_scenarios_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # 1. Prepare evaluation DataFrame
    df = shot_scenarios_df.copy()
    X_cols = context_features + action_features

    # 2. Encode categorical columns in-memory for fast vector prediction
    X_encoded = pd.DataFrame(index=df.index)
    for col in X_cols:
        if col in label_encoders:
            X_encoded[col] = label_encoders[col].transform(df[col].astype(str))
        else:
            X_encoded[col] = df[col]

    # 3. Fast Vectorized Predictions (Inference Only)
    df['exp_runs'] = runs_model.predict(X_encoded[X_cols]) 
    df['wicket_prob'] = wickets_model.predict_proba(X_encoded[X_cols])[:, 1]

    # 4. Vectorized Probability-Weighted Calculations
    # (P(Shot) * Outcome)
    df['weighted_exp_runs'] = df['exp_runs'] * df['exp_shot_prob']
    df['weighted_wicket_prob'] = df['wicket_prob'] * df['exp_shot_prob']

    # 5. Delivery-Level Aggregations (Group by Delivery, sum over Shots)
    delivery_group_cols = [c for c in action_features if c != 'shot'] + ['phase', 'innings']
    # delivery_group_cols = [c for c in delivery_group_cols if c in df.columns]

    ####### Add another df that calculates sum of exp_runs and exp_wickets purely by summing up weighted runs and weighted exp_wickets

    exp_runs_wkts_df = df.groupby(delivery_group_cols).agg(
        total_runs = ("weighted_exp_runs", "sum"),
        total_wickets = ("weighted_wicket_prob", "sum"),
        total_scenarios = ('weighted_exp_runs', 'count')
    ).reset_index()

    actual_context_scenarios = exp_runs_wkts_df['total_scenarios'].min()

    exp_runs_wkts_df['runs_per_ball'] = exp_runs_wkts_df['total_runs']

    # exp_runs_wkts_df['runs_per_ball'] = exp_runs_wkts_df['total_runs']/actual_context_scenarios

    exp_runs_wkts_df['wickets_per_ball'] = exp_runs_wkts_df['total_wickets']

    # exp_runs_wkts_df['wickets_per_ball'] = exp_runs_wkts_df['total_wickets']/actual_context_scenarios


    df = get_exp_runs_weightages(
        input_df,
        df,
        groupby_cols=['innings', 'phase', 'line', 'length'],

    )

    df_sorted = df.sort_values(by='exp_shot_prob', ascending=False)
    # 2. Group by delivery columns and aggregate    
    delivery_expectations = df_sorted.groupby(delivery_group_cols, as_index=False).agg(
        # batter_exp_runs = ('context_scaled_exp_runs', 'sum'),
        # batter_wicket_prob = ('context_scaled_exp_wickets', 'sum'),

        # bowler_runs_conceded = ('weighted_exp_runs', 'sum'),
        # bowler_wicket_exp = ('weighted_wicket_prob', 'mean'),

        # matchup_exp_runs = ('phasewise_scaled_exp_runs', 'sum'),
        # matchup_wicket_prob = ('phasewise_scaled_exp_wickets', 'sum'),

        highest_prob_shot=('exp_shot', 'first'),              # Takes the shot with max probability
        highest_shot_probability=('exp_shot_prob', 'first'),
        number_of_balls_faced = ('exp_shot', 'size'),
        runs_scored = ('exp_runs', 'first')
    )

    return (df, delivery_expectations, exp_runs_wkts_df)




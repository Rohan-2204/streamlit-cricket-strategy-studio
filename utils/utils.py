
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
import seaborn as sns

import plotly.graph_objects as go
import plotly.express as px


def lighten_color(hex_color, amount):
    hex_color = hex_color.lstrip("#")

    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)

    # r = round(r + (255 - r) * amount)
    # g = round(g + (255 - g) * amount)
    # b = round(b + (255 - b) * amount)

    r = round(r * (1 - amount))
    g = round(g * (1 - amount))
    b = round(b * (1 - amount))
    return f"#{r:02X}{g:02X}{b:02X}"



def get_unique_teams(df: pd.DataFrame, exclude_team: str) -> list:
    """Returns a list of rival teams excluding the selected team."""
    return [
        team for team in df["batting_team"].dropna().unique()
        if team != exclude_team
    ]

def get_batsmen_by_team(df: pd.DataFrame, team_name: str) -> list:
    """Retrieves unique batsmen for a given team."""
    return df.loc[
        df["batting_team"] == team_name, "batsman_on_strike_fn"
    ].dropna().unique().tolist()

def get_bowlers_by_team(df: pd.DataFrame, team_name: str) -> list:
    """Retrieves unique bowlers for a given team."""
    return df.loc[
        df["bowling_team"] == team_name, "bowler_fn"
    ].dropna().unique().tolist()

def get_bowling_styles_by_team(df: pd.DataFrame, team_name: str) -> list:
    """Retrieves unique bowling styles for a given team."""
    return df.loc[
        df["bowling_team"] == team_name, "bowler_bowling_style"
    ].dropna().unique().tolist()




def get_plain_pitch_stumps_markings_figure(
    pitch_coords,
    x_coord = 'x_coord',
    y_coord = 'y_coord',
    fig_height = 700,
    fig_width = 100,
    pitch_color = "rgba(240, 230, 140, 0.2)"
):

    df = pitch_coords.copy()

    pitch_edges = df[df['point_description'] == 'edge'].reset_index(drop = True)
    stumps = df[df['point_description'].isin(['stumps'])].reset_index(drop = True)
    marking_lines = df[df['point_description'].isin(['markings'])].reset_index(drop = True)

    pitch_x_max = pitch_edges[x_coord].max()
    pitch_y_max = pitch_edges[y_coord].max()

    fig = go.Figure()

    # 3. Draw the main outer pitch boundary rectangle
    # Using the extreme width (366cm) and length (2012cm) from data
    fig.add_shape(
        type="rect",
        x0=0, 
        y0=0, 
        x1= pitch_x_max, 
        y1= pitch_y_max,
        line=dict(
            color="#d5ab6f", 
            width=0.5
        ),
        fillcolor = pitch_color,
        layer = 'below'
    )
    # grouped = stumps_markings.groupby(['point_description', 'end'])

    # for (name, end), group in grouped:

    fig.add_trace(
        go.Scatter(
            x = stumps[x_coord],
            y = stumps[y_coord],
            mode='markers',
            marker = dict(
                color = 'black',
                size = 7
            ),
            zorder=10
        )
    )

    fig.add_trace(
        go.Scatter(
            x = marking_lines[x_coord],
            y = marking_lines[y_coord],
            mode='markers',
            marker = dict(
                color = '#1c1c84',
                size = 8
            ),
            zorder=10
        )
    )

    fig.update_layout(
        xaxis=dict(
            range=[-20, pitch_x_max + 20], 
            showgrid=False, 
            zeroline=False
        ),
        yaxis=dict(
            range=[-50, pitch_y_max + 50], 
            showgrid=False, 
            zeroline=False
        ),
        width = fig_width,
        height = fig_height,
        showlegend=False,
        plot_bgcolor='white'
    )


    return fig


def get_stumps_line_on_pitch(
    fig,
    pitch_coords,
    stumps_lines_needed = ['off stump', 'leg stump'],
):
    
    off_leg_line = pitch_coords[
        (pitch_coords['point_name'].isin(['off stump', 'leg stump']))
        &
        (pitch_coords['point_description'] == 'stumps')
    ].groupby(['point_description', 'point_name'])

    for (_, _), group in off_leg_line:

        fig.add_trace(
            go.Scatter(
                x = group['x_coord'],
                y = group['y_coord'],
                mode = 'lines',
                line = dict(color = 'black', width = 1.5, dash = 'dot')
            )
        )

    return fig


def get_lines_lengths_on_pitch(
    pitch_fig,
    pitch_coords,
    grouping_cols = ['point_name', 'end', 'bowling_type'],
    x_coord = 'x_coord',
    y_coord = 'y_coord',
    color = ''
    
):
    df = pitch_coords.copy()

    grouped = df.groupby(grouping_cols)


    for (_, name, end), group in grouped:
        
        # Sort by x to draw left-to-right horizontal lines or y for vertical lines
        group = group.sort_values(by=[x_coord, y_coord])

        if len(group) >= 2:
            pitch_fig.add_trace(
                go.Scatter(
                    x=group[x_coord],
                    y=group[y_coord],
                    mode='lines',
                    name=f"{name}",
                    line=dict(color = color, width=1.5, dash='dot'),
                    hoverinfo='name'
                )
            )

    
    return pitch_fig



def add_pitch_length_annotations(fig, pitch_coords, bowling_type='pace'):
    """
    Modular helper to add length annotations (Yorker, Full, Good, etc.)
    on the left side of the pitch heatmap based on pitch coordinates.
    """
    length_coords = pitch_coords[
        (pitch_coords['point_description'] == 'length') & 
        ((pitch_coords['bowling_type'] == bowling_type) | (pitch_coords['bowling_type'].isna()))
    ]

    # Calculate average y_coord for each length bucket
    length_midpoints = length_coords.groupby('point_name')['y_coord'].mean().to_dict()

    # Get x boundaries to place annotations just outside the pitch on the left
    min_x = pitch_coords['x_coord'].min() if 'x_coord' in pitch_coords.columns else 0

    for length_name, y_pos in length_midpoints.items():
        # Format display text (e.g., 'short_of_good_length' -> 'Short Of Good')
        label_text = length_name.replace('_', ' ').title()
        
        fig.add_annotation(
            x=min_x + 180,  # Slight offset to the left of the pitch border
            y=y_pos,
            text=f"<b>{label_text}</b>",
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            font=dict(
                size=13, 
                color="#333333"
            ),
            # bgcolor="#FFFFFF",
            bgcolor="rgba(255, 255, 255, 0.2)",  # 20% opacity white background
            # layer="below",
            align="right"
        )

    return fig


def add_pitch_side_annotations(fig, pitch_coords, batting_style='right_handed'):
    """
    Modular helper to add Off Side and Leg Side annotations 
    at the top of the pitch based on the batter's stance.
    """
    min_x = pitch_coords['x_coord'].min() if 'x_coord' in pitch_coords.columns else -2
    max_x = pitch_coords['x_coord'].max() if 'x_coord' in pitch_coords.columns else 2
    max_y = pitch_coords['y_coord'].max() if 'y_coord' in pitch_coords.columns else 22

    # Determine sides based on handedness
    is_right_handed = 'right' in batting_style.lower()
    
    left_side_label = "<b>OFF SIDE</b>" if is_right_handed else "<b>LEG SIDE</b>"
    right_side_label = "<b>LEG SIDE</b>" if is_right_handed else "<b>OFF SIDE</b>"

    # Top Left Annotation
    fig.add_annotation(
        x=min_x + (max_x - min_x) * 0.25,
        y=max_y + 0.5,  # Slightly above top boundary
        text=left_side_label,
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        font=dict(size=12, color="#1F77B4")
    )

    # Top Right Annotation
    fig.add_annotation(
        x=min_x + (max_x - min_x) * 0.75,
        y=max_y + 0.5,  # Slightly above top boundary
        text=right_side_label,
        showarrow=False,
        xanchor="center",
        yanchor="bottom",
        font=dict(size=12, color="#1F77B4")
    )

    return fig




def get_plain_ground_and_pitch_figure(
    radius=66.0,
    pitch_x_half=1.83,
    pitch_y_half=10.06,
    fig_height=700,
    fig_width=700,
    outfield_color="#2ca02c",
    pitch_color="#c9a777"
):
    """
    Constructs the base T20 cricket ground structure with origin (0,0) at the center.
    Draws the boundary rope and the perfectly scaled central pitch.
    """
    fig = go.Figure()

    # 1. Map and draw the boundary rope (Outfield Perimeter)
    theta = np.linspace(0, 2 * np.pi, 200)
    ground_x = radius * np.cos(theta)
    ground_y = radius * np.sin(theta)

    fig.add_trace(go.Scatter(
        x=ground_x, y=ground_y,
        mode='lines',
        line=dict(color = outfield_color, width=3),
        name=f'Boundary Rope ({int(radius)}m)',
        fill='toself',
        # fillcolor=outfield_color,
        hoverinfo='none',
        # zorder=10
    ))

    # 2. Layer the central scaled turf pitch rectangular shape
    fig.add_shape(
        type="rect",
        x0=-pitch_x_half, y0=-pitch_y_half, 
        x1=pitch_x_half, y1=pitch_y_half,
        line=dict(
            color = pitch_color, 
            width=20,
        ),
        fillcolor=pitch_color,
        name="Match Pitch",
    )

    # 3. Apply standard sports science coordinates & strict aspect ratios
    padding = radius + 20
    fig.update_layout(
        xaxis=dict(range=[-padding, padding], showgrid=False, zeroline=True, visible=False),
        yaxis=dict(
            range=[-padding, padding], showgrid=False, zeroline=True, visible=False,
            scaleanchor="x", scaleratio=1  # Lock 1:1 aspect ratio to avoid distortion
        ),
        width=fig_width,
        height=fig_height,
        showlegend=False,
        # plot_bgcolor='white'
    )

    return fig


def calculate_bowler_runs_by_direction(
        master_df, 
        ground_angles_df, 
        player_in_question = 'bowler',
        player_name = 'Shami'
    ):

    """
    Filters master_df for a specific bowler, aggregates runs conceded, balls bowled,
    and boundaries by shot direction, and merges the stats with ground_angles_df.
    """
    # 1. Filter ball-by-ball data for the selected bowler

    if player_in_question == 'bowler':
        player_df = master_df[master_df['bowler_fn'] == player_name].copy()
    else:
        player_df = master_df[master_df['batsman_on_strike_fn'] == player_name].copy()

    if player_df.empty:
        raise ValueError(f"No delivery data found for {player_in_question}: {player_name}")

    # Calculate total runs conceded per ball (runs off bat + extras)

    # 2. Aggregate metrics by shot direction
    agg_dict = {
        'runs_conceded': ('runs_off_bat', 'sum'),
        'balls_bowled': ('runs_off_bat', 'count'),
        '4s_conceded': ('runs_off_bat', lambda x: (x == 4).sum()),
        '6s_conceded': ('runs_off_bat', lambda x: (x == 6).sum()),
        'wickets': ('wicket_counter', 'sum')
    }
    direction_stats = player_df.groupby('direction').agg(**agg_dict).reset_index()

    # 3. Merge with ground_angles_df mapping
    merged_df = pd.merge(
        ground_angles_df,
        direction_stats,
        left_on='shot_direction',
        right_on='direction',
        how='left'
    )

    # 4. Fill unshot/unhit zones with zero and calculate rates
    merged_df['runs_conceded'] = merged_df['runs_conceded'].fillna(0).astype(int)
    merged_df['balls_bowled'] = merged_df['balls_bowled'].fillna(0).astype(int)
    merged_df['4s_conceded'] = merged_df['4s_conceded'].fillna(0).astype(int)
    merged_df['6s_conceded'] = merged_df['6s_conceded'].fillna(0).astype(int)
    merged_df['wickets'] = merged_df['wickets'].fillna(0).astype(int)

    # 5. Aggregate by general field sector (e.g. 'covers', 'mid wicket', 'fine leg')
    sector_summary = merged_df.groupby(['general_direction', 'start_angle', 'end_angle']).agg(
        total_runs=('runs_conceded', 'sum'),
        total_balls=('balls_bowled', 'sum'),
        total_4s=('4s_conceded', 'sum'),
        total_6s=('6s_conceded', 'sum'),
        total_wickets=('wickets', 'sum')
    ).reset_index().sort_values(by = 'start_angle', ascending = False)

    # st.dataframe(sector_summary)
    return merged_df, sector_summary



def get_sector_color(pct):
    # if pct < 5:
    #     return "#50DC53"  
    # elif pct < 10:
    #     return "#27AF23" 
    # elif pct < 20:
    #     return "#166213" 
    # else:
    #     return "#051504" 

    if pct < 5:
        return "#D9F99D"
    elif pct < 10:
        return "#84CC16"
    elif pct < 20:
        return "#22C55E"
    else:
        return "#166534"
    

def plot_player_field_partitions_with_runs(
    ground_angles_df,
    master_df,
    player_name,
    player_in_question='bowler',
    batting_style='',
    radius = 66.0,
    striker_stumps_y = 10.06,
    half_pitch_width = 1.83,
    fig_height = 700,
    fig_width = 700,
    line_width=1.5,
    outfield_color="#000000",
    # outfield_color="#2ca02c",
    pitch_color="#c9a777"
):
    """
    Draws sector partition rays on the ground and overlays run annotations 
    color-coded by their percentage share of overall runs.
    """

    # Filter by batting style if provided
    if isinstance(batting_style, list) and len(batting_style) > 1:
        filter_value = 'right_handed'
    else:
        style_str = batting_style[0] if isinstance(batting_style, list) else batting_style
        filter_value = style_str.lower().strip().replace(" ", "_")


    if batting_style is not None and batting_style != '':

        ground_angles_df = ground_angles_df[
            ground_angles_df['batting_style'] == filter_value
        ].reset_index(drop=True)

    # 1. Get merged sector data
    _, sector_summary = calculate_bowler_runs_by_direction(
        master_df, 
        ground_angles_df, 
        player_in_question=player_in_question,
        player_name=player_name
    )

    ground_fig = get_plain_ground_and_pitch_figure(
            radius = radius,
            pitch_x_half = half_pitch_width,
            pitch_y_half = striker_stumps_y,
            fig_height = fig_height,
            fig_width = fig_width,
            outfield_color=outfield_color,
            pitch_color = pitch_color
        )

    df = ground_angles_df.copy()
    all_angles = pd.concat([df['start_angle'], df['end_angle']]).unique()

    for angle in all_angles:
        angle_deg = float(angle)
        rad = np.deg2rad(angle_deg + 90)
        
        boundary_x = radius * np.cos(rad)
        boundary_y = radius * np.sin(rad)
        
        ground_fig.add_trace(go.Scatter(
            x=[0, boundary_x],
            y=[striker_stumps_y, boundary_y],
            mode='lines',
            line=dict(color='black', width=line_width, dash='dashdot'),
            hoverinfo='none',
            # showlegend=False,
            zorder = 100
        ))

    # 3. Calculate total runs across all sectors for percentage breakdown
    total_runs_all_sectors = sector_summary['total_runs'].sum()

    sector_summary['runs_pct'] = sector_summary['total_runs'] * 100 / total_runs_all_sectors if total_runs_all_sectors > 0 else 0.0

    sector_summary['badge_color'] = sector_summary['runs_pct'].apply(get_sector_color)



    # st.dataframe(sector_summary)
    # 4. Add color-coded run annotations at the center of each sector arc
    for _, row in sector_summary.iterrows():
        start = float(row['start_angle'])
        end = float(row['end_angle'])

        # st.write(start, end,row['total_runs'],row['runs_pct'],row['badge_color'])

        if start > end:
    # Sector crosses 0 degrees
            angles = np.linspace(start, end + 360, 200)
        else:
            angles = np.linspace(start, end, 200)
        angles = angles % 360
        rads = np.deg2rad(angles + 90)

        arc_x = radius * np.cos(rads)
        arc_y = (radius * np.sin(rads))
        
        # Closed wedge shape: Striker Stumps -> Arc -> Striker Stumps
        wedge_x = [0] + list(arc_x) + [0]
        wedge_y = [striker_stumps_y] + list(arc_y) + [striker_stumps_y]

        # Draw filled partition sector trace
        ground_fig.add_trace(go.Scatter(
            x=wedge_x,
            y=wedge_y,
            fill='toself',
            fillcolor=row['badge_color'],
            line=dict(color='rgba(0,0,0,0)'), 
            hoverinfo='text',
            hovertext=f"{row['general_direction'].upper()}<br>Runs: {row['total_runs']} ({row['runs_pct']:.1f}%)",
            # showlegend=False,
            zorder=0
        ))
        if start > end:
            mid_angle = ((start + (end + 360)) / 2) % 360
        else:
            mid_angle = (start + end) / 2

        # Radial positioning (~72% out from striker's stumps)
        label_radius = radius * 1.2
        rad = np.deg2rad(mid_angle + 90)
        label_x = label_radius * np.cos(rad)
        label_y = (label_radius * np.sin(rad))
        # label_y = striker_stumps_y + (label_radius * np.sin(rad))

        # Calculate percentage share
        sector_runs = row['total_runs']
        run_pct = (sector_runs / total_runs_all_sectors * 100) if total_runs_all_sectors > 0 else 0.0

        disp_text = f'''
                    <b>
                      {sector_runs} ({row['total_balls']})
                    </b> 
                    <br> 
                    4s-{row['total_4s']} 
                    <br>
            6s-{row['total_6s']}
            '''
        # Plot formatted text trace


        ground_fig.add_annotation(
                x=label_x,
                y=label_y,
                text=disp_text,
                showarrow=False,
                font=dict(
                    size=15,
                    color="white"
                    # color="#010008"
                ),
                # bgcolor="#010008",
                # bordercolor="#010008",
                # borderwidth=1,
                borderpad=0.1,
            )

        # wedge_x = [0] + list(label_x) + [0]
        # wedge_y = [striker_stumps_y] + list(label_y) + [striker_stumps_y]

        

    legend_items = [
        ("< 5%", "#D9F99D", "Run Share"),
        ("5-10%", "#84CC16", "Run Share"),
        ("10-20%", "#22C55E", "Run Share"),
        ("≥ 20%", "#166534", "Run Share"),
    ]

    legend_x = 0.82
    legend_y = 0.98
    line_spacing = 0.055

    for i, (pct_range, color, description) in enumerate(legend_items):

        y = legend_y - i * line_spacing

        # Colour box
        ground_fig.add_shape(
            type="rect",
            xref="paper",
            yref="paper",
            x0=legend_x,
            x1=legend_x + 0.025,
            y0=y - 0.018,
            y1=y + 0.012,
            fillcolor=color,
            line=dict(width=0),
        )

        # Text
        ground_fig.add_annotation(
            xref="paper",
            yref="paper",
            x=legend_x + 0.035,
            y=y - 0.003,
            text=f"<b>{pct_range}</b> — {description}",
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            font=dict(
                size=15,
                color="white"
            ),
        )

    annotations_df = pd.DataFrame({
        'batting_style': ['right_handed', 'left_handed', 'right_handed', 'left_handed'],
        'label' : ['Off Side', "Off Side", 'Leg Side', 'Leg Side'],
        'x' : [0.15, 0.85, 0.85, 0.15],
        'y' : [0.55, 0.55, 0.55, 0.55],
    })


    for _, rows in annotations_df[annotations_df['batting_style'] == filter_value].iterrows():
        ground_fig.add_annotation(
            xref="paper", yref="paper",
            x=rows['x'], y=rows['y'],
            text=rows['label'],
            showarrow=False,
            align="center",
            font=dict(size=14, color='black'),
            bgcolor="rgba(240, 240, 240, 0.8)",
            bordercolor="#cccccc",
            borderwidth=1,
            borderpad=6
        )

    return ground_fig


def get_batting_profile(
    master_df: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    """
    Generate batting profile aggregated by the specified columns.

    Parameters
    ----------
    master_df : pd.DataFrame
        Ball-by-ball dataframe.
    group_cols : list[str]
        Columns to group by (e.g. ['batting_team', 'phase'] or
        ['batsman_on_strike_fn']).

    Returns
    -------
    pd.DataFrame
    """

    batting_df = (
        master_df.groupby(group_cols)
        .agg(
            runs=("runs_off_bat", "sum"),
            balls=("legal_delivery", "sum"),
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
            false_shots_number = ('batsman_nic_balls_counter', 'sum'),
        )
        .reset_index()
    )

    batting_df['half_centuries'] = batting_df['half_centuries'] - batting_df['centuries']

    batting_df["dot_ball_pct"] = (
        batting_df["dots"] * 100 / batting_df["balls"]
    ).round(2)
    
    batting_df["run_rate"] = (
        batting_df["runs"] * 6 / batting_df["balls"]
    ).round(2)

    batting_df["bat_overall_sr"] = (
        batting_df["runs"] * 100 / batting_df["balls"]
    ).round(2)

    batting_df["bat_overall_avg"] = (
        batting_df["runs"]
        / batting_df["dismissals"].replace(0, np.nan)
    ).round(2)

    batting_df["boundary_pct"] = (
        batting_df["boundaries"] * 100 / batting_df["balls"]
    ).round(2)

    batting_df["balls_per_boundary"] = (
        batting_df["balls"]
        / batting_df["boundaries"].replace(0, np.nan)
    ).round(2)

    batting_df["balls_per_4s"] = (
        batting_df["balls"]
        / batting_df["fours"].replace(0, np.nan)
    ).round(2)

    batting_df["balls_per_6s"] = (
        batting_df["balls"]
        / batting_df["sixes"].replace(0, np.nan)
    ).round(2)

    batting_df["dismissal_rate"] = (
        batting_df["balls"]
        / batting_df["dismissals"]
    ).round(2)


    batting_df["rotation_pct"] = (
        (batting_df["singles"] + batting_df["twos"] + batting_df["threes"])
        * 100
        / batting_df["balls"]
    ).round(2)


    batting_df['false_shot_%'] = (
        batting_df['false_shots_number'] * 100/batting_df['balls']
    ).round(2)

    return batting_df




def get_bowling_profile(
    master_df: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    """
    Generate bowling profile aggregated by the specified columns.

    Parameters
    ----------
    master_df : pd.DataFrame
        Ball-by-ball dataframe.
    group_cols : list[str]
        Columns to group by (e.g. ['bowler_fn'] or ['bowling_team', 'phase']).

    Returns
    -------
    pd.DataFrame
    """

    bowling_df = (
        master_df.groupby(group_cols)
        .agg(
            runs_conceded = ('bowler_runs_conceded_per_ball', 'sum'),
            balls = ('legal_delivery', 'sum'),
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
            false_shots_number = ('batsman_nic_balls_counter', 'sum')
        )
        .reset_index()
    )

    bowling_df["overall_eco"] = (
        bowling_df["runs_conceded"] * 6 / bowling_df["balls"]
    ).round(2)

    bowling_df["bowl_overall_avg"] = (
        bowling_df["runs_conceded"]
        / bowling_df["wickets"].replace(0, np.nan)
    ).round(2)

    bowling_df["bowl_overall_sr"] = (
        bowling_df["balls"]
        / bowling_df["wickets"].replace(0, np.nan)
    ).round(2)

    bowling_df["balls_per_boundary_conc"] = (
        bowling_df["balls"]
        / bowling_df["boundaries"].replace(0, np.nan)
    ).round(2)

    bowling_df["balls_per_4s_conc"] = (
        bowling_df["balls"]
        / bowling_df["fours"].replace(0, np.nan)
    ).round(2)

    bowling_df["balls_per_6s_conc"] = (
        bowling_df["balls"]
        / bowling_df["sixes"].replace(0, np.nan)
    ).round(2)

    bowling_df["dot_ball_pct"] = (
        bowling_df["dot_balls"] * 100 / bowling_df["balls"]
    ).round(2)

    bowling_df['false_shot_%'] = (
        bowling_df['false_shots_number'] * 100 / bowling_df['balls']
    ).round(2)

    return bowling_df


def get_pairs(x):
    players = sorted(set(x))
    if len(players) < 2:
        return [(players[0], None)]
    
    pairs = []
    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            pairs.append((players[i], players[j]))
    return pairs



def plot_batsman_pitch_heatmap(
    bat_df, 
    pitch_coords, 
    batsman_name, 
    bowling_type='pace', 
    batting_style = '',
    metric='runs_off_bat', 
    agg_func='',
    pitch_color = '',
    title_text = '',
    groupby_cols = ['x_pos', 'y_pos', 'line', 'length'],
    MAX_THRESHOLD = 'max',
    # heatmap_number = 0,
):
    
    """
    Plots a heatmap matching the exact geometric x_coord and y_coord 
    boundaries defined in the pitch coordinates dataframe.
    """
    # 1. Clean data mapping references (Match tracking data strings to pitch coordinate strings)

    df = bat_df.copy()

    df['line'] = df['line'].str.strip().str.lower()
    df['length'] = df['length'].str.strip().str.lower()

    if 'bowling_type' in df.columns:
        df = df[
            df['bowling_type']== bowling_type
        ].reset_index(drop = True)

    pitch_coords = pitch_coords[
        (pitch_coords['batting_style'] == batting_style)
    ].reset_index(drop = True)

    # st.write(df)
    # 2. Extract spatial midpoints from Pitch Coordinates Dataframe
    # For X-coordinates (Lines)
   
    line_coords = pitch_coords[
        (pitch_coords['point_description'] == 'line' )
    ]
    line_midpoints = line_coords.groupby('point_name')[['x_coord']].mean().to_dict()['x_coord']

    # For Y-coordinates (Lengths depend on pace/spin splits)
    length_coords = pitch_coords[
        (pitch_coords['point_description'] == 'length') & 
        (pitch_coords['batting_style'] == batting_style) &
        ((pitch_coords['bowling_type'] == bowling_type) | 
         (pitch_coords['bowling_type'].isna()))
    ]

    length_midpoints = length_coords.groupby('point_name')[['y_coord']].mean().to_dict()['y_coord']

    # Map coordinates onto tracking data rows
    df['x_pos'] = df['line'].map(line_midpoints)
    df['y_pos'] = df['length'].map(length_midpoints)


    # Drop records that can't be mapped onto the pitch layout coordinates
    df = df.dropna(subset=['x_pos', 'y_pos'])

    # 3. Calculate selected metrics
    if metric == 'boundary_pct':
        zone_metrics = df.groupby(groupby_cols).agg(
            val=('boundaries', 'sum'),
            balls=('runs_off_bat', 'size')
        ).reset_index()
        zone_metrics['value'] = (zone_metrics['val'] / zone_metrics['balls'] * 100).round(1)
    
    elif metric == 'strike_rate':
        zone_metrics = df.groupby(groupby_cols).agg(
            val = ('runs_off_bat', 'sum'),
            balls = ('runs_off_bat', 'size')
        ).reset_index()
        zone_metrics['value'] = (zone_metrics['val'] * 100/zone_metrics['balls']).round(1)
    
    elif metric == 'dot_ball_pct':
        zone_metrics = df.groupby(groupby_cols).agg(
            val=('runs_off_bat', lambda x: (x == 0).sum()),
            balls=('runs_off_bat', 'size')
        ).reset_index()
        zone_metrics['value'] = (zone_metrics['val'] / zone_metrics['balls'] * 100).round(1)
    
    elif metric == 'average':
        zone_metrics = df.groupby(groupby_cols).agg(
            val = ('runs_off_bat', "sum"),
            wickets = ('wicket_counter', 'sum')
        ).reset_index()
        zone_metrics['value'] = (zone_metrics['val'] / zone_metrics['wickets']).round(2)

    else:

        # target_col = 'runs_off_bat' if metric == 'runs_off_bat' else 'wicket_counter'
        target_col = metric

        if target_col not in df.columns:

            return st.error("Specified column is not present in the dataframe")
        

        if agg_func is None:
            return st.error("Calculation not available for the metric in question. Please provide an aggregate function to check the metric on the pitch heatmap ")
        zone_metrics = df.groupby(
            groupby_cols
        )[target_col].agg(agg_func).reset_index()
        
        zone_metrics.rename(columns={target_col: 'value'}, inplace=True)
        

    # Generate Heatmap

    lengths_df = pitch_coords[
        (pitch_coords['bowling_type'] == bowling_type)
    ].reset_index(drop = True)

    # st.dataframe(zone_metrics)

    fig = get_plain_pitch_stumps_markings_figure(
        pitch_coords, 
        fig_width=400, 
        fig_height= 800 ,
        pitch_color=pitch_color
    )

    fig = get_stumps_line_on_pitch(
        fig,
        pitch_coords,
        stumps_lines_needed = ['off stump', 'leg stump']
    )

    fig = get_lines_lengths_on_pitch(
        fig, 
        lengths_df, 
        color='rgba(0,0,0,0.15)'
    )

    
    # 5. Inject spatial heatmap overlay onto layout coordinate points
    if MAX_THRESHOLD == 'max':
        MAX_THRESHOLD = zone_metrics['value'].max()



    fig.add_trace(
        go.Heatmap(
            x=zone_metrics['x_pos'],
            y=zone_metrics['y_pos'],
            z=zone_metrics['value'],
            text=zone_metrics.apply(lambda r: f"Line: {r['line']}<br>Length: {r['length']}", axis=1),
            colorscale='YlOrRd',
            opacity=0.7,
            zmin = 0,
            zmax=MAX_THRESHOLD,
            zsmooth='best',
            hovertemplate='%{text}<br>Value: %{z}<extra></extra>'
        )
    )
    
    fig.update_layout(
        # title=dict(text=f" {title_text} \n for {batsman_name}", x=0.1),
        margin=dict(l=30, r=0, t=20, b=0),  
            xaxis=dict(
            showticklabels=False,  # Hides tick values/numbers
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            showticklabels=False,  # Hides tick values/numbers
            showgrid=False,
            zeroline=False
        ),

        showlegend=False
    )

    fig = add_pitch_side_annotations(
        fig,
        pitch_coords,
        batting_style=batting_style
    )


    # if heatmap_number == 0:
    fig = add_pitch_length_annotations(
        fig,
        pitch_coords=pitch_coords,
        bowling_type=bowling_type
    )

        
    return fig






def plot_bowler_pitch_heatmap(
    bowl_df, 
    pitch_coords, 
    bowler_name, 
    bowling_type='pace',
    batting_style = 'right_handed',
    metric='runs_off_bat', 
    agg_func='',
    pitch_color = '',
    reverse_colors = False,
    title_text = '',
    MAX_THRESHOLD = 'max'
):
    
    """
    Plots a heatmap matching the exact geometric x_coord and y_coord 
    boundaries defined in the pitch coordinates dataframe.
    """
    # 1. Clean data mapping references (Match tracking data strings to pitch coordinate strings)

    df = bowl_df.copy()

    df['line'] = df['line'].str.strip().str.lower()
    df['length'] = df['length'].str.strip().str.lower()

    pitch_coords = pitch_coords[
        (pitch_coords['batting_style'] == batting_style.lower().strip().replace(" ", "_"))
    ].reset_index(drop = True)



    ################# This lineeeeeeeeee
    if 'batsman_on_strike_batting_style' in df.columns:
        df = df[
            df['batsman_on_strike_batting_style'] == batting_style
            # .str.lower()
            # .str.replace(" ", "_")
        ].reset_index(drop=True)


    # 2. Extract spatial midpoints from Pitch Coordinates Dataframe
    # For X-coordinates (Lines)
    
    line_coords = pitch_coords[
        pitch_coords['point_description'] == 'line'
    ]
    line_midpoints = line_coords.groupby('point_name')[['x_coord']].mean().to_dict()['x_coord']
    
    # For Y-coordinates (Lengths depend on pace/spin splits)
    length_coords = pitch_coords[
        (pitch_coords['point_description'] == 'length') & 
        ((pitch_coords['bowling_type'] == bowling_type) | 
        (pitch_coords['bowling_type'].isna())) 
    ]
    length_midpoints = length_coords.groupby('point_name')[['y_coord']].mean().to_dict()['y_coord']
    
    # Map coordinates onto tracking data rows
    df['x_pos'] = df['line'].map(line_midpoints)
    df['y_pos'] = df['length'].map(length_midpoints)
    
    # st.dataframe(df)

    # Drop records that can't be mapped onto the pitch layout coordinates
    df = df.dropna(subset=['x_pos', 'y_pos'])

    # 3. Calculate selected metrics
    if metric == 'boundary_pct':
        zone_metrics = df.groupby(['x_pos', 'y_pos', 'line', 'length']).agg(
            val=('boundaries', 'sum'),
            balls=('runs_off_bat', 'size')
        ).reset_index()
        zone_metrics['value'] = (zone_metrics['val'] / zone_metrics['balls'] * 100).round(1)
    
    elif metric == 'strike_rate':
        zone_metrics = df.groupby(['x_pos', 'y_pos', 'line', 'length']).agg(
            balls = ('runs_off_bat', 'size'),
            wickets = ('wicket_counter', 'sum')
        ).reset_index()
        zone_metrics['value'] = (zone_metrics['balls']/zone_metrics['wickets']).round(1)
        # zone_metrics = zone_metrics[zone_metrics['value'] != 0]  # Filter out rows where 'value' is zero
    
    elif metric == 'dot_ball_pct':
        zone_metrics = df.groupby(['x_pos', 'y_pos', 'line', 'length']).agg(
            val=('runs_off_bat', lambda x: (x == 0).sum()),
            balls=('runs_off_bat', 'size')
        ).reset_index()
        zone_metrics['value'] = (zone_metrics['val'] / zone_metrics['balls'] * 100).round(1)
    
    elif metric == 'average':
        zone_metrics = df.groupby(['x_pos', 'y_pos', 'line', 'length']).agg(
            runs = ('runs_off_bat', "sum"),
            wickets = ('wicket_counter', 'sum')
        ).reset_index()
        # zone_metrics['value'] = (zone_metrics['runs'] / zone_metrics['wickets']).round(2) if zone_metrics['wickets'] != 0 else 0
        zone_metrics['value'] = np.where(
            zone_metrics['wickets'] != 0,
            (zone_metrics['runs'] / zone_metrics['wickets']).round(2),
            0  # Default fallback value when wickets == 0
        )
        # zone_metrics = zone_metrics[zone_metrics['value'] != 0]  # Filter out rows where 'value' is zero

    else:

        # target_col = 'runs_off_bat' if metric == 'runs_off_bat' else 'wicket_counter'
        target_col = metric

        if target_col not in df.columns:

            return st.error("Specified column is not present in the dataframe")
        

        if agg_func is None:
            return st.error("Calculation not available for the metric in question. Please provide an aggregate function to check the metric on the pitch heatmap ")
        zone_metrics = df.groupby(
            ['x_pos', 'y_pos', 'line', 'length']
        )[target_col].agg(agg_func).reset_index()
        
        zone_metrics.rename(columns={target_col: 'value'}, inplace=True)
        

    # st.dataframe(df)
    # st.dataframe(zone_metrics)
    # Generate Heatmap

    lengths_df = pitch_coords[pitch_coords['bowling_type'] == bowling_type].reset_index(drop = True)

    fig = get_plain_pitch_stumps_markings_figure(
        pitch_coords, 
        fig_width=400, 
        fig_height= 800 ,
        pitch_color=pitch_color
    )

    fig = get_stumps_line_on_pitch(
        fig,
        pitch_coords,
        stumps_lines_needed = ['off stump', 'leg stump']
    )

    fig = get_lines_lengths_on_pitch(
        fig, 
        lengths_df, 
        color='rgba(0,0,0,0.15)'
    )

    
    if MAX_THRESHOLD == 'max':
        MAX_THRESHOLD = zone_metrics['value'].max()


    fig.add_trace(
        go.Heatmap(
            x=zone_metrics['x_pos'],
            y=zone_metrics['y_pos'],
            z=zone_metrics['value'],
            text=zone_metrics.apply(lambda r: f"Line: {r['line']}<br>Length: {r['length']}", axis=1),
            colorscale='YlOrRd',
            # reversescale = reverse_colors,
            zmin = 0,
            zmax=MAX_THRESHOLD,
            opacity=0.7,
            zsmooth='best',
            hovertemplate='%{text}<br>Value: %{z}<extra></extra>'
        )
    )
    
    fig.update_layout(
        # title=dict(text=f" {title_text} \n for {bowler_name}", x=0.1),
        # title=dict(text=f"{bowler_name} - {metric.replace('_',' ').title()} ({bowling_type.upper()})", x=0),
        margin=dict(l=30, r=0, t=20, b=0),  
        showlegend=False,
        xaxis=dict(
            showticklabels=False,  # Hides tick values/numbers
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            showticklabels=False,  # Hides tick values/numbers
            showgrid=False,
            zeroline=False
        ),
    )

    fig = add_pitch_length_annotations(
        fig,
        pitch_coords=pitch_coords,
        bowling_type=bowling_type
    )

    
    fig = add_pitch_side_annotations(
        fig,
        pitch_coords,
        batting_style=batting_style
    )
    
    
    return fig





def plot_team_run_rate_comparison(
    df: pd.DataFrame,
    selected_team: str,
    highlight_color: str = "#FF1E27",  # Bright color for the selected team
    color_map_df = pd.DataFrame(),
    grayscale_color: str = "#C9C7C7",  # Gray shadow color for rival teams
    secondary_color = '',
    innings: list[int] = None, # type: ignore
    title: str = "Mean Current Run Rate Maintained at End of Each Over",
):
    """
    Plots a over-by-over run rate comparison chart highlighting the selected team
    against other teams in gray.
    
    Parameters:
    - df: Ball-by-ball DataFrame (e.g., team_batting_df_bbb)
    - selected_team: Name of the team to highlight in bright color
    - highlight_color: Hex or CSS color string for the active team
    - grayscale_color: Hex or CSS color string for comparative background teams
    - innings: Optional list of innings integers to filter, e.g. [1] or [1, 2]
    - title: Custom chart title
    """
    filtered_df = df.copy()

    # Filter by Innings if specified
    if innings:
        filtered_df = filtered_df[filtered_df['innings'].isin(innings)]

    # Compute run rates grouped by team and over floor
    
    run_rate_graph_df = filtered_df.copy()
    # Fetch unique teams present in dataset
    all_teams = run_rate_graph_df['batting_team'].dropna().unique()

    # # Build discrete color map (Brighter for selected team, gray for others)
    
    color_map = {
        team: (highlight_color if team == selected_team else grayscale_color)
        for team in all_teams
    }

    # color_map = {
    #     row['team_name'] : row['primary_color'] for i,row in color_map_df.iterrows()
    # }

    # Generate Line Plot
    fig = px.line(
        run_rate_graph_df,
        x='overs_floor',
        y='crr',
        color='batting_team',
        color_discrete_map=color_map,
        markers=True,
        title=title
    )

    # Fine-tune line opacities and visual hierarchy
    for trace in fig.data:
        if trace.name == selected_team:
            trace.line.width =4
            trace.marker.size = 8
            trace.opacity = 1.0
        else:
            trace.line.width = 1.5
            trace.marker.size = 3
            trace.opacity = 0.2  # Dim rival lines for clean background context

    # Custom Layout Adjustments
    fig.update_layout(
        xaxis_title="Overs",
        yaxis_title="Current Run Rate",
        hovermode= False,
        margin=dict(l=10, r=10, t=40, b=10),
        legend_title_text="Batting Team",        
        # plot_bgcolor=secondary_color,
        # paper_bgcolor=secondary_color,
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=False)
    )

    return fig


def plot_partnership_runs(
    df: pd.DataFrame,
    selected_team: str = None,
    innings: list[int] = None,
    color_map = {},
    bar_color: str = "#1F77B4",
    secondary_color = '',
    title: str = "Partnership Runs by Wicket"
):
    """
    Plots a line graph showing runs added for each partnership/wicket.
    
    Parameters:
    - df: Ball-by-ball DataFrame containing 'batting_team', 'partnership_id', 'runs', and 'innings'.
    - selected_team: Optional team name string to filter the dataset.
    - innings: Optional list of integers to filter innings, e.g., [1] or [1, 2].
    - line_color: Hex or CSS color string for the partnership line.
    - title: Custom chart title.
    
    Returns:
    - Plotly Express Figure object
    """
    filtered_df = df.copy()

    # Filter by selected team if provided
    if selected_team:
        filtered_df = filtered_df[filtered_df['batting_team'] == selected_team]

    # Filter by innings if provided
    if innings:
        filtered_df = filtered_df[filtered_df['innings'].isin(innings)]

    # Calculate runs per partnership ID
    batting_partnerships_df = (
        filtered_df.groupby(['phase', 'batting_team', 'partnership_id'], as_index=False)
        .agg(
            partnership_runs=('runs', 'sum'),
            partnership_balls=('runs', 'size')
        )
        .sort_values(['phase', "partnership_id"], ascending = False)
    )

    batting_partnerships_df['partnership_id'] = batting_partnerships_df['partnership_id'] + 1

    # # Generate Line Plot
    # fig = px.line(
    #     batting_partnerships_df,
    #     x="partnership_id",
    #     y="partnership_runs",
    #     markers=True,
    #     hover_data=['partnership_runs', 'partnership_balls'],
    #     title=title
    # )

    # # Update line color and trace attributes
    # fig.update_traces(
    #     line=dict(color=line_color, width=3),
    #     marker=dict(size=8)
    # )

    # # Custom Layout Adjustments
    # fig.update_layout(
    #     xaxis_title="Partnership for Wicket Number",
    #     yaxis_title="Runs Added",
    #     xaxis=dict(tickmode='linear', dtick=1),  # Forces integer ticks for wicket numbers
    #     hovermode="x unified",
    #     margin=dict(l=10, r=10, t=40, b=10)
    # )

    fig = px.bar(
        batting_partnerships_df,
        x="partnership_id",
        y="partnership_runs",
        color="phase",
        color_discrete_map=color_map,
        text="partnership_runs",  # Displays run values on top of bars
        hover_data=['partnership_runs', 'partnership_balls'],
        title=title
    )

    # Customize bar appearance and data label placement
    fig.update_traces(
        # marker_color=bar_color,
        textposition="outside",  # Positions total runs right above the bar
        textfont=dict(size=12, color="white"),
        hovertemplate="<b>Wicket %{x}</b><br>Runs: %{y}<br>Balls: %{customdata[1]}<extra></extra>"
    )

    # Custom Layout Adjustments
    fig.update_layout(
        barmode = 'stack',
        xaxis_title="Partnership for Wicket Number",
        yaxis_title="Runs Added",
        xaxis=dict(
            tickmode='linear', 
            dtick=1,
            showgrid=False
        ),
        plot_bgcolor=secondary_color,
        paper_bgcolor=secondary_color,
        hovermode = False,
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis=dict(showgrid=False)
    )
    return fig


def plot_false_shots_by_over(
    df: pd.DataFrame,
    innings: list[int] = [],
    secondary_color = '',
    color_map = {},
    bar_color: str = "#1F77B4",
    title: str = "False Shots Induced by Over (Runs Scored Included)"
) :
    """
    Plots a bar chart showing the number of false shots induced per over,
    with runs scored off false shots displayed on top/inside the bars.
    
    Parameters:
    - df: Ball-by-ball DataFrame (e.g., team_bowling_df_bbb)
    - selected_team: Optional team name string to filter by bowling team
    - innings: Optional list of innings integers to filter, e.g. [1] or [1, 2]
    - bar_color: Hex or CSS color string for the bars
    - title: Custom chart title
    """
    filtered_df = df.copy()

    if innings and 'innings' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['innings'].isin(innings)]

    # Grouping Data
    group_cols = ['phase','overs_floor']
    if 'innings' in filtered_df.columns and len(filtered_df['innings'].unique()) > 1:
        group_cols.append('innings')

    false_shot_df = filtered_df.groupby(group_cols, as_index=False).agg(
        false_shot_num=('batsman_nic_balls_counter', 'sum'),
        wickets_num=('wicket_counter', 'sum'),
        runs_false_shot=('batsman_nic_runs_counter', 'sum')
    ).sort_values(group_cols, ascending = False)

    if 'innings' in false_shot_df.columns:
        false_shot_df['innings'] = false_shot_df['innings'].astype(str)

    # Build Chart
    fig = px.bar(
        false_shot_df,
        y="overs_floor",
        x="false_shot_num",
        # color="innings" if 'innings' in false_shot_df.columns else None,
        color= 'phase',
        color_discrete_map= color_map,
        # barmode="group",
        orientation = 'h',
        text="wickets_num",
        title=title,
    )

    # Trace Formatting
    fig.update_traces(
        textposition="outside",
        texttemplate="%{text}",
        textfont=dict(size=15, color="white"),
        hoverinfo='skip',
        hovertemplate=None,
    )

    # if 'innings' not in false_shot_df.columns:
    #     fig.update_traces(marker_color=bar_color)

    # Layout Updates (No Hover, No Gridlines)
    fig.update_layout(
        yaxis_title="Over Number",
        xaxis_title="False Shots Induced",
        hovermode=False,
        plot_bgcolor=secondary_color,
        paper_bgcolor=secondary_color,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, tickmode='linear', dtick=1),
        yaxis=dict(showgrid=False, autorange="reversed"),
    )

    return fig



def plot_economy_rate_comparison(
    df: pd.DataFrame,
    selected_team: str,
    metric = '',
    highlight_color: str = "#FF1E27",
    grayscale_color: str = "#A0A0A0",
    secondary_color = '',
    innings: list[int] = [],
    title: str = "Over-wise Economy Rate Comparison Across Teams"
):
    """
    Plots an over-by-over economy rate comparison chart highlighting 
    the selected team against all rival teams in gray.
    
    Parameters:
    - df: Ball-by-ball DataFrame (e.g., team_bowling_df_bbb or team_batting_df_bbb)
    - selected_team: Team name string to highlight in bright color
    - highlight_color: Hex or CSS color string for the selected team
    - grayscale_color: Hex or CSS color string for other teams
    - innings: Optional list of innings integers to filter, e.g. [1] or [1, 2]
    - title: Custom chart title
    """
    filtered_df = df.copy()

    # Identify team column (handles either bowling_team or batting_team)
    team_col = 'bowling_team' 

    if innings and 'innings' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['innings'].isin(innings)]

    # Compute Economy Rate grouped by team and over floor
    economy_rate_df = get_bowling_profile(
        filtered_df,
        [team_col, 'overs_floor']
    )

    label_to_col_dict = {
            'Bowling Average' : 'bowl_overall_avg',
            'Economy Rate' : 'overall_eco',
            'Bowling Strike-Rate' : 'bowl_overall_sr',
            'Dot Ball %' : 'dot_ball_pct'
        }

    all_teams = economy_rate_df[team_col].dropna().unique()

    # color_map = {
    #     team: (highlight_color if team == selected_team else grayscale_color)
    #     for team in all_teams
    # }

    color_map = {
            team: (highlight_color if team == selected_team else grayscale_color)
            for team in all_teams
        }
    

    # Generate Chart
    fig = px.line(
        economy_rate_df,
        x='overs_floor',
        y=label_to_col_dict[metric],
        color=team_col,
        color_discrete_map=color_map,
        markers=True,
        title=title
    )

    # Style Traces: Highlight selected team, dim rival teams
    for trace in fig.data:
        trace.hoverinfo = 'skip'
        trace.hovertemplate = None

        if trace.name == selected_team:
            trace.line.width = 4
            trace.marker.size = 8
            trace.opacity = 1.0
        else:
            trace.line.width = 1.8
            trace.marker.size = 5
            trace.opacity = 0.15  # Shadow effect for comparison

    # Layout Adjustments (No Hover, No Gridlines)
    fig.update_layout(
        xaxis_title="Over Number",
        yaxis_title=metric,
        hovermode=False,
        legend_title_text="Team",
        # plot_bgcolor=secondary_color,
        # paper_bgcolor=secondary_color,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=True, tickmode='linear', dtick=2),
        yaxis=dict(showgrid=False)
    )

    return fig



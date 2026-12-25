import streamlit as st

def apply_container_backgrounds(
    bg_color: str = "#1E222D",
    border_color: str = "#2A2F3D",
    border_radius: str = "10px",
    padding: str = "1rem"
):
    """
    Injects custom CSS to style every Streamlit container or element 
    whose test-id or key starts with 'st-container'.
    
    Parameters:
    - bg_color: Hex/RGB background color string
    - border_color: Hex/RGB border color string
    - border_radius: CSS border-radius value
    - padding: CSS padding value inside containers
    """
    css_styles = f"""
    <style>
        /* Matches st.container wrappers or custom key assignments starting with 'st-container' */
        div[data-testid*="st-container"],
        div[data-testid*="stVerticalBlockBorderWrapper"]:has(div[key*="st-container"]) {{
            background-color: {bg_color} !important;
            border: 1px solid {border_color} !important;
            border-radius: {border_radius} !important;
            padding: {padding} !important;
            margin-bottom: 1rem !important;
        }}
    </style>
    """
    # Inject styling into the app DOM
    st.html(css_styles)
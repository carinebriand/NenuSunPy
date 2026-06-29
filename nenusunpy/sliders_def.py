#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
Author: Carine BRIAND
Version: 1.0
Creation date: December 2025
Description: Package that manages the button style (CSS instructions) and some widgets, for NenuSunPy
HISTORY:
    Version 1.0 (12/2025): First release of the package
    Version 1.1 (02/2026): Inclusion of the class RebinSliders
'''
import astropy.units as u
from astropy.time import Time

import numpy as np

import ipywidgets as widgets
from IPython.display import display
from ipywidgets import IntRangeSlider, FloatRangeSlider,HBox, Layout, interactive,FloatSlider,interactive_output
import dill
import threading

#-----------------------------------------------
def Css_ButtonStyle():
    # CSS style for button design 
    return {'button_color': 'lightblue', 'font_weight': 'bold'}
#-----------------------------------------------
def Css_ButtonLayout():
    return widgets.Layout(width='150px', height='40px', margin='10px 20px 10px 0px')

# ----------------------------------------------------------
def on_lims_change(event_ax,ax1,ax3):
    global updating
    print(event_ax)
    # To avoid infinite recusion
    if updating:
        return

    # Activate the flag
    updating = True

    # Get the limit of the event
    xlim = event_ax.get_xlim()
    ylim = event_ax.get_ylim()
    # Update the other axis

    if event_ax == ax1:
        ax3.set_xlim(xlim)
        ax3.set_ylim(ylim)
    else:
        ax1.set_xlim(xlim)
        ax1.set_ylim(ylim)
    # Redraw the figure
    #fig.canvas.draw_idle()

    # Deactivate flag
    updating = False

# ----------------------------------------------------------------
result = {}
def year_month_selector():
    global result

    options1 = [
        ('2023', '2023'),
        ('2024', '2024'),
        ('2025', '2025'),
        ('2026', '2026'),
        ('2027', '2027')
    ]
    options2 = [
        ('January', '01'),
        ('February', '02'),
        ('March', '03'),
        ('April', '04'),
        ('May', '05'),
        ('June', '06'),
        ('July', '07'),
        ('August', '08'),
        ('September', '09'),
        ('October', '10'),
        ('November', '11'),
        ('December', '12')
    ]

    dropdown1 = widgets.Dropdown(
        options=options1,
        value='2025',
        description='Choose a year:',
        disabled=False,
        style={'description_width': '150px'},
        layout=widgets.Layout(margin='0 10px 0 0')
    )

    dropdown2 = widgets.Dropdown(
        options=options2,
        value='09',
        description='Choose a month:',
        disabled=False,
        style={'description_width': '150px'},
        layout=widgets.Layout(margin='0 10px 0 0')
    )

    button = widgets.Button(
        description='Validate',
        disabled=False,
        button_style='',
        tooltip='Click to validate your choice',
        icon='check'
    )

    output = widgets.Output()

    def on_button_click(b):
        global result
        result['year'] = dropdown1.value
        result['month'] = dropdown2.value
        with output:
            output.clear_output()
            #print(f"Validation : Year = {result['year']}, Month = {result['month']}")

    button.on_click(on_button_click)

    display(widgets.VBox([
        widgets.HBox([dropdown1, dropdown2, button]),
        output
    ]))
# ---------------------------------------------------------------------------------
result = {}
def NDA_year_month_selector():
    global result

    options1 = [
        ('2013', '2013'),
        ('2014', '2014'),
        ('2015', '2015'),
        ('2016', '2016'),
        ('2017', '2017'),
        ('2018', '2018'),
        ('2019', '2019'),
        ('2020', '2020'),
        ('2021', '2021'),
         ('2022', '2022'),     
        ('2023', '2023'),
        ('2024', '2024'),
        ('2025', '2025'),
        ('2026', '2026'),
        ('2027', '2027')
    ]
    options2 = [
        ('January', '01'),
        ('February', '02'),
        ('March', '03'),
        ('April', '04'),
        ('May', '05'),
        ('June', '06'),
        ('July', '07'),
        ('August', '08'),
        ('September', '09'),
        ('October', '10'),
        ('November', '11'),
        ('December', '12')
    ]

    dropdown1 = widgets.Dropdown(
        options=options1,
        value='2026',
        description='Choose a year:',
        disabled=False,
        style={'description_width': '150px'},
        layout=widgets.Layout(margin='0 10px 0 0')
    )

    dropdown2 = widgets.Dropdown(
        options=options2,
        value='02',
        description='Choose a month:',
        disabled=False,
        style={'description_width': '150px'},
        layout=widgets.Layout(margin='0 10px 0 0')
    )

    button = widgets.Button(
        description='Validate',
        disabled=False,
        button_style='',
        tooltip='Click to validate your choice',
        icon='check'
    )

    output = widgets.Output()

    def on_button_click(b):
        global result
        result['year'] = dropdown1.value
        result['month'] = dropdown2.value
        with output:
            output.clear_output()
            #print(f"Validation : Year = {result['year']}, Month = {result['month']}")

    button.on_click(on_button_click)

    display(widgets.VBox([
        widgets.HBox([dropdown1, dropdown2, button]),
        output
    ]))
#------------------------------
def get_selected_values():
    return result.get('year'), result.get('month')
 #---------------------------   
updating = False
def on_xlims_change(event_ax, ax1, ax2, fig):
    global updating

    # To avoid infinite recusion
    if updating:
        return

    # Activate the flag
    updating = True

    # Get the limit of the event
    xlim = event_ax.get_xlim()
    ylim = event_ax.get_ylim()
    # Update the other axis
    if event_ax == ax1:
        ax2.set_xlim(xlim)
        ax2.set_ylim(ylim)
    else:
        ax1.set_xlim(xlim)
        ax1.set_ylim(ylim)
    # Redraw the figure
    fig.canvas.draw_idle()

    # Deactivate flag
    updating = False
#-------------------------------------------------
def on_xlims_change3axis(event_ax, ax1, ax2, ax3,fig):
    global updating

    # To avoid infinite recusion
    if updating:
        return

    # Activate the flag
    updating = True

    # Get the limit of the event
    xlim = event_ax.get_xlim()
    ylim = event_ax.get_ylim()
    # Update the other axis
    if event_ax == ax1:
        ax2.set_xlim(xlim)
        ax2.set_ylim(ylim)
        ax3.set_xlim(xlim)
        ax3.set_ylim(ylim)
    if event_ax == ax2:
        ax1.set_xlim(xlim)
        ax1.set_ylim(ylim)
        ax3.set_xlim(xlim)
        ax3.set_ylim(ylim)
    else:
        ax1.set_xlim(xlim)
        ax1.set_ylim(ylim)
        ax2.set_xlim(xlim)
        ax2.set_ylim(ylim)
    # Redraw the figure
    fig.canvas.draw_idle()

    # Deactivate flag
    updating = False
#  ------------------------------------------------
def Css_WidgetStyle():
    '''
    CSS styles for some widget display (buttons and sliders)
    '''
    from IPython.display import HTML
    HTML("""
    <style>
        .widget-toggle-button {
            border-radius: 30px !important;
        }
    </style>
    """)


    from IPython.display import display, HTML
    css = """
    <style>
        .widget-slider .widget-readout {
            width: 200px !important;
        }
    </style>
    """
# -------------------------------------------------------------
# Callback for the Time Rebin Slider
def on_sliderTimeRebin_change(change, value_sliderTimeRebin):
#    global value_sliderTimeRebin
    value_sliderTimeRebin[0] = change['new']
    
# -------------------------------------------------------------
# Callback for the Frequency Rebin Slider
def on_sliderFreqRebin_change(change, value_sliderFreqRebin):
#    global value_sliderFreqRebin
    value_sliderFreqRebin[0] = change['new']

#----------------------------------------------------------
def get_buttons_state(button1, button2, button3, button4, button5, button6, button7):
    return {
        "StokesI": button1.value,
        "StokesQ": button2.value,
        "StokesU": button3.value,
        "StokesV": button4.value,
        "StokesQI": button5.value,
        "StokesUI": button6.value,
        "StokesVI": button7.value
    }
def get_parallactic_state(button1):
    return {
        "Yes": button1.value,
    }
#-----------------------------------------------
def restore_DILL(fname='workspace_save2.dill'):
# FNAME: a string with the .dill filename to read (ex: 'workspace_save2.dill')
# VERBOSE: Set it to 'Y' to get the list of the restored variables
#
# USAGE from the main code:
#   variables = restore_DILL(fname='workspace_save2.dill')
#   locals().update(variables) 
#   The following line lists the restored variables
#   print("Available variables:", list(variables.keys())) 

# Load the file
    with open(fname, "rb") as f:
        restore_objet = dill.load(f)
    return restore_objet 
#-----------------------------------------------------------------------
def on_button_model(b):
    with out:
        print(f"Selected density model: {dm_model.value}")
# ---------------------------------------------------------------------

class RebinSliders:
    def __init__(self, sli):
        """
        sli : un objet qui doit avoir les méthodes on_sliderTimeRebin_change et on_sliderFreqRebin_change
        """
        self.value_sliderTimeRebin = [1]  
        self.value_sliderFreqRebin = [1]

        self.sliderTimeRebin = widgets.IntSlider(
            value=1, min=1, max=10, step=1,
            continuous_update=True,
            readout=True,
            readout_format='d',
            description='Time rebining factor:',
            layout=Layout(width='500px'),
            style={'description_width': '200px'}
        )

        self.sliderFreqRebin = widgets.IntSlider(
            value=1, min=1, max=10, step=1,
            continuous_update=True,
            readout=True,
            readout_format='d',
            description='Frequency rebining factor:',
            layout=Layout(width='500px'),
            style={'description_width': '200px'}
        )

        # Link the callbacks
        self.sliderTimeRebin.observe(lambda change: sli.on_sliderTimeRebin_change(change, self.value_sliderTimeRebin), names='value')
        self.sliderFreqRebin.observe(lambda change: sli.on_sliderFreqRebin_change(change, self.value_sliderFreqRebin), names='value')

    def display(self):
        """Sliders display"""
        display(HBox([self.sliderTimeRebin, self.sliderFreqRebin]))

    def get_values(self):
        """Return values as tuple (timeRebin, freqRebin)"""
        return self.value_sliderTimeRebin[0], self.value_sliderFreqRebin[0]
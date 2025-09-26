### Imports

#General imports
import sys
import numpy as np
import os
import pickle
import json
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch

# VisPy imports
import vispy
from vispy import scene
from vispy.scene import visuals
from vispy import app

# PyQt6 imports
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QPushButton, 
                            QSlider, QFileDialog, QMessageBox, QCheckBox, 
                            QScrollArea, QDialog, QVBoxLayout, QHBoxLayout, 
                            QTextEdit, QTextBrowser)
import PyQt6.QtWidgets as QtWidgets
from PyQt6.QtCore import QTimer, Qt

# Import the 3D model components
# add model folder to path

sys.path.append(os.path.join(os.path.dirname(__file__), 'model'))

from model_w_prolif import Simulation as Model3D

# -------------------------------------------------
# Helper functions for data generation
# -------------------------------------------------
def generate_3d_cells(ncells, expanse, init_mode="random"):
    """Generate initial 3D cell positions and polarities"""
    if init_mode == "random":
        # Random distribution throughout the 3D expanse, centered at origin
        x = (np.random.rand(ncells, 3) - 0.5) * expanse
        p = np.random.normal(size=(ncells, 3))  # Apicobasal polarity
        q = np.random.normal(size=(ncells, 3))  # Planar cell polarity
        
    elif init_mode == "clustered":
        # Clustered around the origin with adaptive radius
        center = 0.0  # Center at origin instead of expanse/2
        
        # Adaptive cluster radius for 3D
        min_radius = expanse * 0.05
        max_radius = expanse * 0.35
        
        scale_factor = np.cbrt(ncells / 100.0)  # Cube root for 3D
        cluster_radius = min_radius + (max_radius - min_radius) * min(scale_factor, 1.0)
        
        # Generate positions in a spherical cluster
        phi = np.random.uniform(0, 2*np.pi, ncells)  # Azimuthal angle
        costheta = np.random.uniform(-1, 1, ncells)  # Cosine of polar angle
        theta = np.arccos(costheta)
        radii = np.random.uniform(0, cluster_radius**3, ncells)
        radii = np.cbrt(radii)  # Cube root for uniform distribution in sphere
        
        x = np.zeros((ncells, 3))
        x[:, 0] = center + radii * np.sin(theta) * np.cos(phi)
        x[:, 1] = center + radii * np.sin(theta) * np.sin(phi)
        x[:, 2] = center + radii * np.cos(theta)
        
        # Ensure cells stay within bounds (centered around origin)
        x = np.clip(x, -expanse/2, expanse/2)
        
        # Random polarities
        p = np.random.normal(size=(ncells, 3))
        q = np.random.normal(size=(ncells, 3))
        
    elif init_mode == "sphere":
        # Arranged on a sphere surface with polarities pointing inward
        center = 0.0  # Center at origin instead of expanse/2
        
        # Adaptive sphere radius
        min_radius = expanse * 0.1
        max_radius = expanse * 0.45
        
        # Calculate sphere surface area needed for reasonable spacing
        surface_area_per_cell = 4.0  # Approximate surface area per cell
        total_surface_area = ncells * surface_area_per_cell
        desired_radius = np.sqrt(total_surface_area / (4 * np.pi))
        
        sphere_radius = np.clip(desired_radius, min_radius, max_radius)
        
        if ncells <= 3:
            sphere_radius = max(min_radius * 0.5, expanse * 0.05)
        
        # Distribute cells on sphere using Fibonacci spiral
        indices = np.arange(0, ncells, dtype=float) + 0.5
        phi = np.arccos(1 - 2*indices/ncells)
        theta = np.pi * (1 + 5**0.5) * indices
        
        x = np.zeros((ncells, 3))
        x[:, 0] = center + sphere_radius * np.sin(phi) * np.cos(theta)
        x[:, 1] = center + sphere_radius * np.sin(phi) * np.sin(theta)
        x[:, 2] = center + sphere_radius * np.cos(phi)
        
        # Set polarities to point inward (toward center)
        p = np.zeros((ncells, 3))
        p[:, 0] = center - x[:, 0]
        p[:, 1] = center - x[:, 1]
        p[:, 2] = center - x[:, 2]
        
        # Random planar cell polarity (perpendicular to apicobasal)
        q = np.random.normal(size=(ncells, 3))
        # Make q perpendicular to p using Gram-Schmidt
        for i in range(ncells):
            q[i] = q[i] - np.dot(q[i], p[i]) * p[i] / np.dot(p[i], p[i])
    
    else:
        raise ValueError(f"Unknown initialization mode: {init_mode}")
    
    # Normalize polarities
    p /= np.linalg.norm(p, axis=1)[:, None]
    q /= np.linalg.norm(q, axis=1)[:, None]
    
    # Create particle mask (None for single type)
    p_mask = None
    
    return p_mask, x, p, q

# -------------------------------------------------
# Simulation wrapper class
# -------------------------------------------------
class Simulation3DGUI:
    def __init__(self, ncells=50, expanse=30, init_mode="random"):
        # Initialize simulation parameters
        self.expanse = expanse
        self.running = False
        self.current_step = 0
        
        # Recording functionality
        self.recording = False
        self.recorded_positions = []
        self.recorded_polarities_p = []
        self.recorded_polarities_q = []
        self.recorded_masks = []
        self.recording_step_counter = 0  # Counter for render_delay-based recording
        
        # 3D model simulation parameters (fixed dt=0.2) - must be defined before reinitialize
        self.sim_dict = {
            'device': 'cuda',
            'dtype': torch.float32,
            'dt': 0.2,  # Fixed time step
            'eta': 0.1,
            'lambdas': [1.0, 0.0, 0.0, 0.0],  # [lambda0, lambda1_ABP, lambda1_PCP, lambda2]
            'yield_every': 1,
            'random_seed': 42,
            'yield_steps': 1,
            'verbose': False,
            'notes': 'GUI 3D simulation',
            'output_folder': 'temp_simulation',
            'max_cells': 10_000,  # Maximum number of cells
            'prolif_delay': 0,  # Delay before cell proliferation starts
            'prolif_rate': 0.0,  # Cell division probability (0.0 = no division)
            'bound_radius': None  # Spherical boundary radius (None = no boundary)
        }
        
        # Initialize the 3D simulation object
        self.model_3d = None
        
        # Generate initial data and initialize simulation
        self.reinitialize(ncells, init_mode)

    def initialize_3d_simulation(self):
        """Initialize the 3D model simulation"""
        try:
            # Create data tuple for the simulation
            data_tuple = (self.p_mask, self.x, self.p, self.q)
            self.sim_dict['data'] = data_tuple
            
            # Initialize the simulation
            self.model_3d = Model3D(self.sim_dict)
            
            # Initialize simulation state
            self.x_torch, self.p_torch, self.q_torch, self.p_mask_torch = self.model_3d.init_simulation(
                self.x, self.p, self.q, self.p_mask
            )
            
            # Update beta array with current division settings
            if hasattr(self.model_3d, 'beta') and self.model_3d.beta is not None:
                if hasattr(self, 'division_enabled') and self.division_enabled:
                    self.model_3d.beta[:] = self.division_probability
                else:
                    self.model_3d.beta[:] = 0.0
            
        except Exception as e:
            print(f"Warning: Could not initialize 3D simulation: {e}")
            self.model_3d = None

    def reinitialize(self, ncells, init_mode):
        """Reinitialize the simulation with new cell configuration"""
        self.p_mask, self.x, self.p, self.q = generate_3d_cells(ncells, self.expanse, init_mode)
        self.current_step = 0
        
        # Reinitialize 3D simulation
        self.initialize_3d_simulation()

    def step(self):
        """Perform one simulation step"""
        if not self.running or self.model_3d is None:
            return
        
        # Store grabbed cell positions before simulation step if grab mode is active
        grabbed_positions = None
        grabbed_indices = None
        if hasattr(self, 'vispy_widget') and hasattr(self.vispy_widget, 'grabbing') and self.vispy_widget.grabbing:
            grabbed_indices = self.vispy_widget.grabbed_cells.copy()
            grabbed_positions = {}
            for idx in grabbed_indices:
                if idx < len(self.x):
                    grabbed_positions[idx] = self.x[idx].copy()
        
        # Perform one time step using the 3D model
        self.x_torch, self.p_torch, self.q_torch, self.p_mask_torch = self.model_3d.time_step(
            self.x_torch, self.p_torch, self.q_torch, self.p_mask_torch, self.current_step
        )
        
        # Update numpy arrays for visualization
        self.x = self.x_torch.detach().cpu().numpy()
        self.p = self.p_torch.detach().cpu().numpy()
        self.q = self.q_torch.detach().cpu().numpy()
        if self.p_mask_torch is not None:
            self.p_mask = self.p_mask_torch.detach().cpu().numpy()
        
        # Restore grabbed cell positions if they were being grabbed
        if grabbed_positions is not None and grabbed_indices is not None:
            import torch
            with torch.no_grad():
                # Create a new tensor to avoid in-place operations on leaf variables
                x_torch_new = self.x_torch.detach().clone()
                
                for idx in grabbed_indices:
                    if idx in grabbed_positions and idx < len(self.x):
                        # Restore position in numpy array
                        self.x[idx] = grabbed_positions[idx]
                        # Also update the PyTorch tensor (out-of-place)
                        if idx < len(x_torch_new):
                            x_torch_new[idx] = torch.tensor(grabbed_positions[idx], 
                                                           dtype=self.x_torch.dtype, 
                                                           device=self.x_torch.device)
                
                # Replace the tensor with the modified version
                self.x_torch = x_torch_new.clone().detach().requires_grad_(True)
        
        self.current_step += 1
        
        # Record data if recording (only every render_delay steps when controlled by GUI)
        if self.recording:
            self.recording_step_counter += 1
            # Record only when step counter matches the recording interval
            if hasattr(self, 'recording_interval') and self.recording_interval > 1:
                if self.recording_step_counter % self.recording_interval == 0:
                    self.recorded_positions.append(self.x.copy())
                    self.recorded_polarities_p.append(self.p.copy())
                    self.recorded_polarities_q.append(self.q.copy())
                    # Use None when p_mask is None, just like model_w_prolif.py
                    self.recorded_masks.append(self.p_mask.copy() if self.p_mask is not None else None)
            else:
                # Default behavior: record every step
                self.recorded_positions.append(self.x.copy())
                self.recorded_polarities_p.append(self.p.copy())
                self.recorded_polarities_q.append(self.q.copy())
                # Use None when p_mask is None, just like model_w_prolif.py
                self.recorded_masks.append(self.p_mask.copy() if self.p_mask is not None else None)
            

    def update_parameters(self, eta=None, lambdas=None, bound_radius=None, prolif_rate=None):
        """Update simulation parameters (dt is fixed at 0.2)"""
        if eta is not None:
            self.sim_dict['eta'] = eta
        if lambdas is not None:
            self.sim_dict['lambdas'] = lambdas
        if bound_radius is not None:
            self.sim_dict['bound_radius'] = bound_radius
        if prolif_rate is not None:
            self.sim_dict['prolif_rate'] = prolif_rate
            
        # Reinitialize simulation with new parameters
        if self.model_3d is not None:
            self.model_3d.eta = self.sim_dict['eta']
            self.model_3d.lambdas = torch.tensor(self.sim_dict['lambdas'], 
                                               device=self.model_3d.device, 
                                               dtype=self.model_3d.dtype)
            self.model_3d.bound_radius = self.sim_dict['bound_radius']
            self.model_3d.prolif_rate = self.sim_dict['prolif_rate']

    def remove_cell(self, idx):
        """Remove a cell at the specified index"""
        if idx >= len(self.x):
            return
            
        # Remove from arrays
        self.x = np.delete(self.x, idx, axis=0)
        self.p = np.delete(self.p, idx, axis=0)
        self.q = np.delete(self.q, idx, axis=0)
        if self.p_mask is not None:
            self.p_mask = np.delete(self.p_mask, idx)
        
        # Reinitialize 3D simulation
        self.initialize_3d_simulation()

# -------------------------------------------------
# Welcome Dialog class
# -------------------------------------------------
class WelcomeDialog3D(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Cell Dynamics Simulation - VisPy Version")
        
        screen = QApplication.primaryScreen().availableGeometry()
        dialog_width = min(900, int(screen.width() * 0.7))
        dialog_height = min(700, int(screen.height() * 0.8))
        self.resize(dialog_width, dialog_height)
        self.setMinimumSize(600, 400)
        
        self.setModal(True)
        
        layout = QVBoxLayout()
        
        text_area = QTextBrowser()
        text_area.setReadOnly(True)
        text_area.setOpenExternalLinks(True)
        text_area.setStyleSheet("""
            QTextEdit {
                background-color: #f8f8f8;
                border: 1px solid #ccc;
                border-radius: 8px;
                padding: 15px;
                font-size: 13px;
                line-height: 1.5;
                color: #333;
            }
        """)
        
        welcome_text = """
<h1 style='color: #2c3e50; text-align: center;'>3D Cellular Polarity Based Adhesion Model</h1>
<h3 style='color: #34495e;'>Welcome! This simulation allows you to explore the 3D cellular polarity based adhesion model
first presented in <a href="https://doi.org/10.7554/eLife.38407">Nissen et al.</a> with advanced interactive 3D visualization.</h3>

<h3 style='color: #2c3e50;'>Model Description</h3>
<ul>
<li><b>Interaction:</b> Cells interact pairwise with their neighbours through the potential </li>
<center>V<sub>ij</sub>(r) = exp(-r<sub>ij</sub>) - S<sub>ij</sub>exp(-r<sub>ij</sub>/β)</center>
<p>where r<sub>ij</sub> is the distance between cells i and j, and S<sub>ij</sub> includes terms for both apicobasal (p) and planar cell polarity (q):
<center>S<sub>ij</sub> = λ₀ + λ₁(p&#770;<sub>i</sub> × r&#770;<sub>ij</sub>) &#8226; (p&#770;<sub>j</sub> × r&#770;<sub>ij</sub>) + λ₂(p&#770;<sub>i</sub> &#8226; q&#770;<sub>i</sub>)(p&#770;<sub>j</sub> &#8226; q&#770;<sub>j</sub>) + λ₃(q&#770;<sub>i</sub> × r&#770;<sub>ij</sub>) &#8226; (q&#770;<sub>j</sub> × r&#770;<sub>ij</sub>)</p></center>
<li><b>Neighbors:</b> Cells only interact with a subset of their Voronoi neighbors in 3D space</li>
<li><b>Dynamics:</b> The simulation assumes overdamped Langevin dynamics</li>
</ul>

<h3 style='color: #2c3e50;'>3D Navigation Controls</h3>
<ul>
<li><b>Camera Direction:</b> Left-click and drag to rotate the 3D view around the scene</li>
<li><b>WASD:</b> Use WASD keys to move the camera position</li>
<li><b>Zoom:</b> Use mouse wheel to zoom in/out. Note that this also increases camera movement speed.</li>
<li><b>SPACE:</b> Press Space bar to pause/resume simulation from the 3D view</li>
</ul>

<h3 style='color: #2c3e50;'>Interactive Cell Tools</h3>
<ul>
<li><b>Place Cell Mode:</b> 
  <ul>
    <li>Select "Place Cell" mode from the toolbar</li>
    <li><b>Left-click:</b> Left-click to place a new cell at the position of the transparent sphere</li>
    <li><b>Shift + Mousewheel:</b> Hold Shift and use the mouse wheel to adjust the distance of the transparent sphere to the camera</li>
    <li>Cells are added with random polarities</li>
  </ul>
</li>
<li><b>Manipulate Cells Mode:</b>
  <ul>
    <li>Select "Manipulate Cells" mode from the toolbar</li>
    <li><b>Hold Left-click:</b> Hold cells within the transparent sphere. Moving the camera will now move the cells</li>
    <li><b>Middle-click (mouse wheel button):</b>  to delete all cells within the transparent sphere</li>
    <li><b>Shift + Mousewheel:</b> Hold Shift and use the mouse wheel to adjust the distance of the transparent sphere to the camera</li>
    <li><b>Ctrl + Mousewheel:</b> Hold Ctrl and use the mouse wheel to adjust the radius of the transparent sphere to the camera</li>

  </ul>
</li>
</ul>

<h3 style='color: #2c3e50;'>Cell Configuration & Initialization</h3>
<ul>
<li><b>Target Cells Slider:</b> Set the desired number of cells (2-500)</li>
<li><b>3D Initial Distributions:</b>
  <ul>
    <li><b>Random:</b> Cells distributed randomly throughout 3D space centered at origin</li>
    <li><b>Clustered:</b> Cells clustered in a 3D spherical volume around origin (radius adapts to cell count)</li>
    <li><b>Sphere Surface:</b> Cells arranged on a spherical surface with polarities pointing inward</li>
  </ul>
</li>
<li><b>Apply Configuration:</b> Reinitialize simulation with selected settings</li>
</ul>

<h3 style='color: #2c3e50;'>Spherical Boundary System</h3>
<ul>
<li><b>Boundary Toggle:</b> Enable/disable spherical boundary potential</li>
<li><b>Boundary Radius:</b> Adjustable radius slider (5-50 units)</li>
<li><b>Physics:</b> Boundary creates a confining potential to keep cells within the spherical region. Assumes a hookean membrane (F = -k * x)</li>
</ul>

<h3 style='color: #2c3e50;'>Simulation Parameters</h3>
<ul>
<li><b>Lambda Parameters (λ₀, λ₁, λ₂, λ₃):</b> Four-component interaction strength controlling:
  <ul>
    <li>λ₀: Base unpolarized adhesion strength</li>
    <li>λ₁: Apicobasal polarity - position coupling</li>
    <li>λ₂: Apicobasal - planar polarity coupling</li>
    <li>λ₃: Planar polarity - position coupling</li>
  </ul>
</li>
<li><b>Noise Strength (η):</b> Controls the noise strength of the model</li>
<li><b>Cell Division Rate:</b> Probability of cell proliferation per timestep per cell</li>
<li><b>Fixed Time Step:</b> dt = 0.2 for stable 3D dynamics</li>
</ul>

<h3 style='color: #2c3e50;'>Polarity Visualization</h3>
<ul>
<li><b>Displays chosen polarity type as bisected balls</b></li>
<li><b>Polarity Type Selection:</b> Switch between apicobasal (p) and planar cell polarity (q) visualization</li>
</ul>

<h3 style='color: #2c3e50;'>Recording & Data Export</h3>
<ul>
<li><b>⏺ Start Recording:</b> Begin capturing simulation timesteps</li>
<li><b>⏹ Stop Recording:</b> End recording session</li>
<li><b>Export Data (.npy & .json):</b> Save recorded data and metadata:
  <ul>
    <li>Data format: (p_mask_lst, x_lst, p_lst, q_lst)</li>
    <li>p_mask_lst: Cell type masks (None for single-type). Included here for compatibility reasons</li>
    <li>x_lst: 3D positions over time</li>
    <li>p_lst: Apicobasal polarities over time</li>
    <li>q_lst: Planar cell polarities over time</li>
  </ul>
</li>
<li><b>Animation Compatibility:</b> Exported data works with animate.py for visualization</li>
<li><b>Status Display:</b> Shows recording state and number of captured timesteps</li>
</ul>
"""
        
        text_area.setHtml(welcome_text)
        layout.addWidget(text_area)
        
        # Button layout
        button_layout = QHBoxLayout()
        
        start_button = QPushButton("Start VisPy 3D Simulation")
        start_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #3498db, stop: 1 #2980b9);
                border: none;
                border-radius: 6px;
                padding: 12px 24px;
                font-weight: bold;
                font-size: 14px;
                color: white;
                min-width: 150px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #5dade2, stop: 1 #3498db);
            }
        """)
        start_button.clicked.connect(self.accept)
        
        button_layout.addStretch()
        button_layout.addWidget(start_button)
        
        layout.addLayout(button_layout)
        self.setLayout(layout)

# -------------------------------------------------
# VisPy 3D Visualization Widget
# -------------------------------------------------
class VisPy3DWidget(QWidget):
    def __init__(self, sim):
        super().__init__()
        self.sim = sim
        self.show_polarity_type = 'ABP'  # 'ABP', 'PCP', or 'none'
        
        # Place cells mode
        self.place_cells_mode = False
        self.ghost_cell_position = None
        self.parent_window = None  # Will be set by main window
        
        # Cell placement distance (adjustable with Ctrl+mouse wheel)
        self.placement_distance = 10.0
        
        # Manipulate cells mode
        self.grab_cells_mode = False
        self.grab_sphere_position = None
        self.grab_sphere_radius = 5.0
        self.grab_distance = 10.0
        self.grabbing = False
        self.grabbed_cells = []  # Indices of grabbed cells
        self.grabbed_offsets = []  # Original offsets from sphere center
        
        self.init_vispy()
        
    def init_vispy(self):
        """Initialize VisPy 3D canvas"""
        # Create VisPy canvas embedded in Qt widget - don't show it separately
        self.canvas = scene.SceneCanvas(keys='interactive', show=False, 
                                       bgcolor='black', size=(800, 600))
        
        # Embed the canvas in this Qt widget
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)  # Remove margins for full canvas
        layout.addWidget(self.canvas.native)
        self.setLayout(layout)
        
        # Add view
        self.view = self.canvas.central_widget.add_view()
        
        # Set up camera - use fly camera for better 3D navigation
        self.view.camera = 'fly'  # 'fly' camera allows better 3D maneuvering
        self.view.camera.fov = 60
        
        # Disable camera's auto-upright behavior to allow free roll
        self.view.camera.roll_on = False
        
        # Add some stability settings to prevent camera jumping
        if hasattr(self.view.camera, 'smooth'):
            self.view.camera.smooth = 0.1  # Add some smoothing if available
        
        # Create scatter plots for cells
        self.cell_scatter = visuals.Markers(scaling=True, alpha=1.0, spherical=True)
        self.view.add(self.cell_scatter)
        
        # Create scatter plots for polarities
        self.polarity_scatter = visuals.Markers(scaling=True, alpha=1.0, spherical=True)
        self.view.add(self.polarity_scatter)
        
        # Create ghost cell for placement mode
        self.ghost_cell_scatter = visuals.Markers(scaling=True, alpha=0.8, spherical=True)
        self.view.add(self.ghost_cell_scatter)
        self.ghost_cell_scatter.visible = False
        
        # Create ghost sphere for grab mode - make it more visible
        self.ghost_sphere_scatter = visuals.Markers(scaling=True, alpha=1.0, spherical=True)
        self.view.add(self.ghost_sphere_scatter)
        self.ghost_sphere_scatter.visible = False
        
        # Create boundary sphere visualization
        self.boundary_sphere = None
        self.boundary_sphere_timer = None
        self.create_boundary_sphere()
        
        # Set up initial view
        self.update_visualization()
        
        # Connect keyboard events
        @self.canvas.connect
        def on_key_press(event):
            if event.text == ' ':
                # Space to toggle simulation
                self.sim.running = not self.sim.running
        # Always use timer-based updates for reliable ghost cell positioning
        # This is more reliable than camera events for fly cameras
        self._setup_camera_update_timer()
        
        # Connect mouse events for cell placement
        @self.canvas.connect
        def on_mouse_press(event):
            if self.place_cells_mode and event.button == 2:  # Right click
                # Get camera-centered position for cell placement
                world_pos = self.get_camera_centered_position()
                self.add_cell_at_position(world_pos)
                # Prevent event from reaching VisPy camera
                event.handled = True
            elif self.grab_cells_mode and event.button == 2:  # Right click
                # Start grabbing cells
                self.start_grabbing()
                # Prevent event from reaching VisPy camera
                event.handled = True
            elif self.grab_cells_mode and event.button == 3:  # Middle click (wheel button)
                # Delete all cells within the ghost sphere
                self.delete_cells_in_sphere()
                # Prevent event from reaching VisPy camera
                event.handled = True
        
        @self.canvas.connect
        def on_mouse_release(event):
            if self.grab_cells_mode and event.button == 2:  # Right click release
                # Stop grabbing cells
                self.stop_grabbing()
                # Prevent event from reaching VisPy camera
                event.handled = True
        
        @self.canvas.connect
        def on_mouse_move(event):
            # When grabbing cells, update their positions but don't interfere with camera
            if self.grab_cells_mode and self.grabbing:
                # Update grabbed cells positions in real-time
                self.update_grabbed_cells_positions()
                # Don't mark as handled so camera can still work with left mouse button
        
        # Connect mouse wheel event
        self.canvas.events.mouse_wheel.connect(self.on_mouse_wheel)
        
    def on_mouse_wheel(self, event):
        # Check if Shift or Ctrl is pressed
        shift_pressed = False
        ctrl_pressed = False
        if hasattr(event, 'modifiers') and event.modifiers:
            # Check for modifiers
            modifiers_str = str(event.modifiers).lower()
            shift_pressed = ('shift' in modifiers_str)
            ctrl_pressed = ('ctrl' in modifiers_str) or ('control' in modifiers_str)
        
        # Also check Qt's native key modifiers if available
        if hasattr(event, 'native') and hasattr(event.native, 'modifiers'):
            from PyQt6.QtCore import Qt
            qt_modifiers = event.native.modifiers()
            if not shift_pressed:
                shift_pressed = bool(qt_modifiers & Qt.KeyboardModifier.ShiftModifier)
            if not ctrl_pressed:
                ctrl_pressed = bool(qt_modifiers & Qt.KeyboardModifier.ControlModifier)
        
        # Get delta value first
        delta = event.delta[1] if hasattr(event, 'delta') and len(event.delta) > 1 else 0
        
        if self.place_cells_mode and shift_pressed:
            # Adjust placement distance with Shift+mouse wheel
            if delta != 0:
                self.placement_distance += delta * 1.0  # Scale factor for sensitivity
                self.placement_distance = max(5.0, min(100.0, self.placement_distance))  # Clamp between 5 and 100
                
                # Update ghost cell position with new distance
                world_pos = self.get_camera_centered_position()
                self.update_ghost_cell_position(world_pos)
            
            # Block the event from reaching VisPy
            event.handled = True
            if hasattr(event, 'accept'):
                event.accept()
            return
        
        elif self.grab_cells_mode and shift_pressed:
            # Adjust grab distance with Shift+mouse wheel
            if delta != 0:
                self.grab_distance += delta * 1.0  # Scale factor for sensitivity
                self.grab_distance = max(5.0, min(100.0, self.grab_distance))  # Clamp between 5 and 100
                
                # Update ghost sphere position with new distance
                world_pos = self.get_camera_centered_position_grab()
                self.update_ghost_sphere_position(world_pos)
            
            # Block the event from reaching VisPy
            event.handled = True
            if hasattr(event, 'accept'):
                event.accept()
            return
        
        elif self.grab_cells_mode and ctrl_pressed:
            # Adjust grab sphere radius with Ctrl+mouse wheel
            # This should work better than Alt+mouse wheel on Windows
            
            radius_change = 0
            
            # Use the delta directly since Ctrl shouldn't interfere like Alt does
            if hasattr(event, 'delta') and len(event.delta) > 1:
                raw_delta = event.delta[1]
                if raw_delta != 0.0:
                    # Use actual delta for smooth control
                    radius_change = raw_delta * 1.0
                else:
                    # Fallback: try Qt native event detection
                    direction_detected = False
                    
                    if hasattr(event, 'native') and event.native is not None:
                        try:
                            # Try Qt native wheel event
                            if hasattr(event.native, 'angleDelta'):
                                qt_delta = event.native.angleDelta()
                                if hasattr(qt_delta, 'y'):
                                    qt_y = qt_delta.y()
                                    if qt_y != 0:
                                        radius_change = 1.0 if qt_y > 0 else -1.0
                                        direction_detected = True
                        except Exception:
                            pass  # Ignore Qt access errors
                    
                    # Simple fallback
                    if not direction_detected:
                        radius_change = 1.0
            else:
                # Fallback: default to increase
                radius_change = 1.0
            
            # Apply the radius change
            self.grab_sphere_radius += radius_change
            self.grab_sphere_radius = max(1.0, min(20.0, self.grab_sphere_radius))  # Clamp between 1 and 20
            
            # Update ghost sphere with new radius
            if self.grab_sphere_position is not None:
                self.update_ghost_sphere_position(self.grab_sphere_position)
            
            # Block the event from reaching VisPy
            event.handled = True
            if hasattr(event, 'accept'):
                event.accept()
            return

    def _setup_camera_update_timer(self):
        """Setup a timer to continuously update ghost objects position"""
        from vispy import app
        self._camera_timer = app.Timer(interval=0.05, connect=self._update_ghost_objects, start=True)
    
    def _update_ghost_objects(self, event):
        """Update ghost cell and sphere positions continuously"""
        if self.place_cells_mode:
            try:
                world_pos = self.get_camera_centered_position()
                self.update_ghost_cell_position(world_pos)
            except Exception as e:
                print(f"Error updating ghost cell: {e}")
        
        if self.grab_cells_mode:
            try:
                world_pos = self.get_camera_centered_position_grab()
                self.update_ghost_sphere_position(world_pos)
            except Exception as e:
                print(f"Error updating ghost sphere: {e}")

    def update_visualization(self):
        """Update the VisPy visualization"""
        if len(self.sim.x) == 0:
            return
        
        positions = self.sim.x

        # Update cell positions with proper 3D spheres
        self.cell_scatter.set_data(positions, 
                                  edge_width=0, 
                                  face_color='green',
                                  size=2.5)
        
        # Update polarity visualization
        if self.show_polarity_type == 'ABP' and hasattr(self.sim, 'p'):
            polarity_pos = positions + 0.2 * self.sim.p
            self.polarity_scatter.set_data(polarity_pos,
                                         edge_width=0,
                                         face_color='red',
                                         size=2.5)
            self.polarity_scatter.visible = True
        elif self.show_polarity_type == 'PCP' and hasattr(self.sim, 'q'):
            polarity_pos = positions + 0.2 * self.sim.q
            self.polarity_scatter.set_data(polarity_pos,
                                         edge_width=0,
                                         face_color='blue',
                                         size=2.5)
            self.polarity_scatter.visible = True
        else:
            self.polarity_scatter.visible = False
        
        # Note: Camera range is set only during initialization to preserve user navigation

    def set_polarity_view(self, polarity_type):
        """Change which polarity type to display"""
        self.show_polarity_type = polarity_type
        self.update_visualization()
    
    def set_place_cells_mode(self, enabled, parent_window=None):
        """Toggle place cells mode"""
        self.place_cells_mode = enabled
        self.parent_window = parent_window
        
        if enabled:
            # Immediately show ghost cell when enabled
            world_pos = self.get_camera_centered_position()
            self.update_ghost_cell_position(world_pos)
        else:
            self.ghost_cell_scatter.visible = False

    def set_grab_cells_mode(self, enabled, parent_window=None):
        """Toggle manipulate cells mode"""
        self.grab_cells_mode = enabled
        self.parent_window = parent_window
        
        if enabled:
            # Immediately show ghost sphere when enabled
            world_pos = self.get_camera_centered_position_grab()
            self.update_ghost_sphere_position(world_pos)
        else:
            self.ghost_sphere_scatter.visible = False
            self.grabbing = False
            self.grabbed_cells = []
            self.grabbed_offsets = []

    def get_camera_centered_position(self):
        """Get position in front of camera at the current placement distance"""
        try:
            camera = self.view.camera
            transform = camera.transform
            
            if transform is not None and hasattr(transform, 'map'):
                # Camera position is the world origin transformed by inverse
                cam_pos = transform.map([0, 0, 0, 1])[:3]
                
                # Forward vector in camera space is (0, 0, -1)
                forward_vec = transform.map([0, 0, -1, 0])[:3]
                
                # Normalize and calculate placement position
                forward_vec /= np.linalg.norm(forward_vec)
                placement_pos = cam_pos + forward_vec * self.placement_distance
                return placement_pos.astype(np.float64)
            
        except Exception as e:
            print(f"Error calculating camera position: {e}")
        
        # Fallback position
        return np.array([0.0, 0.0, -self.placement_distance], dtype=np.float64)
    
    def get_camera_centered_position_grab(self):
        """Get position in front of camera at the current grab distance"""
        try:
            camera = self.view.camera
            transform = camera.transform
            
            if transform is not None and hasattr(transform, 'map'):
                # Camera position is the world origin transformed by inverse
                cam_pos = transform.map([0, 0, 0, 1])[:3]
                
                # Forward vector in camera space is (0, 0, -1)
                forward_vec = transform.map([0, 0, -1, 0])[:3]
                
                # Normalize and calculate grab sphere position
                forward_vec /= np.linalg.norm(forward_vec)
                grab_pos = cam_pos + forward_vec * self.grab_distance
                return grab_pos.astype(np.float64)
            
        except Exception as e:
            print(f"Error calculating grab sphere position: {e}")
        
        # Fallback position
        return np.array([0.0, 0.0, -self.grab_distance], dtype=np.float64)
    
    def add_cell_at_position(self, position):
        """Add a new cell at the specified 3D position"""
        if self.parent_window and hasattr(self.parent_window, 'sim'):
            try:
                # Add small random offset to prevent exact duplicate positions
                offset = np.random.normal(0, 0.1, 3)  # Small random offset
                final_position = position + offset
                
                # Add new cell to existing arrays
                new_x = np.vstack([self.parent_window.sim.x, final_position.reshape(1, 3)])
                
                # Generate random polarities for the new cell
                new_p = np.random.normal(size=(1, 3))
                new_p /= np.linalg.norm(new_p)
                new_q = np.random.normal(size=(1, 3))
                new_q /= np.linalg.norm(new_q)
                
                # Append polarities
                new_p_all = np.vstack([self.parent_window.sim.p, new_p])
                new_q_all = np.vstack([self.parent_window.sim.q, new_q])
                
                # Update simulation data
                self.parent_window.sim.x = new_x
                self.parent_window.sim.p = new_p_all
                self.parent_window.sim.q = new_q_all
                
                # Update mask if it exists
                if self.parent_window.sim.p_mask is not None:
                    new_mask = np.append(self.parent_window.sim.p_mask, False)  # Default to False for new cell
                    self.parent_window.sim.p_mask = new_mask
                
                # Reinitialize the 3D simulation with new data
                self.parent_window.sim.initialize_3d_simulation()
                
                # IMPORTANT: Update numpy arrays after reinitialization
                if self.parent_window.sim.model_3d is not None:
                    self.parent_window.sim.x = self.parent_window.sim.x_torch.detach().cpu().numpy()
                    self.parent_window.sim.p = self.parent_window.sim.p_torch.detach().cpu().numpy()
                    self.parent_window.sim.q = self.parent_window.sim.q_torch.detach().cpu().numpy()
                    if self.parent_window.sim.p_mask_torch is not None:
                        self.parent_window.sim.p_mask = self.parent_window.sim.p_mask_torch.detach().cpu().numpy()
                
                # Update display
                self.parent_window.update_cell_count_display()
                self.update_visualization()
                
                # Force immediate canvas update for visual feedback
                self.canvas.update()
                
                return True
                
            except Exception as e:
                print(f"Error adding cell: {str(e)}")
                return False
        return False
    
    def update_ghost_cell_position(self, position):
        """Update the ghost cell position for visual feedback"""
        if hasattr(self, 'ghost_cell_scatter') and self.place_cells_mode:
            try:
                # Ensure position is a 3D numpy array
                if isinstance(position, (list, tuple)):
                    position = np.array(position)
                
                if len(position) == 3:
                    self.ghost_cell_scatter.set_data(position.reshape(1, 3), 
                                                   edge_color='yellow', 
                                                   face_color=(1, 1, 0, 0.6),
                                                   edge_width=0,
                                                   size=2.5)
                    self.ghost_cell_scatter.visible = True
                else:
                    print(f"Warning: position has wrong shape: {position.shape}")
                    self.ghost_cell_scatter.visible = False
            except Exception as e:
                print(f"Error in update_ghost_cell_position: {e}")
                self.ghost_cell_scatter.visible = False
        else:
            if hasattr(self, 'ghost_cell_scatter'):
                self.ghost_cell_scatter.visible = False

    def update_ghost_sphere_position(self, position):
        """Update the ghost sphere position for visual feedback"""
        if hasattr(self, 'ghost_sphere_scatter') and self.grab_cells_mode:
            try:
                # Ensure position is a 3D numpy array
                if isinstance(position, (list, tuple)):
                    position = np.array(position)
                
                if len(position) == 3:
                    self.grab_sphere_position = position
                    # Size parameter represents diameter, so we need diameter = 2 * radius
                    # The sphere should visually match the actual grabbing area
                    visual_size = self.grab_sphere_radius * 2  # Convert radius to diameter
                    self.ghost_sphere_scatter.set_data(position.reshape(1, 3), 
                                                     edge_color=(1, 0, 0, 1.0),  # Bright red edge
                                                     face_color=(1, 1, 0, 0.6),  # Transparent yellow fill
                                                     edge_width=0,  # No edge for visibility
                                                     size=visual_size)
                    self.ghost_sphere_scatter.visible = True
                    
                    # If grabbing, update grabbed cells positions
                    if self.grabbing and self.grabbed_cells:
                        self.update_grabbed_cells_positions()
                else:
                    print(f"Warning: grab sphere position has wrong shape: {position.shape}")
                    self.ghost_sphere_scatter.visible = False
            except Exception as e:
                print(f"Error in update_ghost_sphere_position: {e}")
                self.ghost_sphere_scatter.visible = False
        else:
            if hasattr(self, 'ghost_sphere_scatter'):
                self.ghost_sphere_scatter.visible = False

    def update_grabbed_cells_positions(self):
        """Update positions of grabbed cells to follow the ghost sphere"""
        if self.grabbing and self.grabbed_cells and self.grab_sphere_position is not None:
            try:
                # First update numpy positions
                for i, (cell_idx, offset) in enumerate(zip(self.grabbed_cells, self.grabbed_offsets)):
                    if cell_idx < len(self.sim.x):
                        # Move cell to sphere position plus its original offset
                        new_position = self.grab_sphere_position + offset
                        self.sim.x[cell_idx] = new_position
                
                # Then update PyTorch tensor using out-of-place operations
                if hasattr(self.sim, 'x_torch') and self.sim.x_torch is not None:
                    import torch
                    with torch.no_grad():
                        x_torch_new = self.sim.x_torch.detach().clone()
                        
                        for i, (cell_idx, offset) in enumerate(zip(self.grabbed_cells, self.grabbed_offsets)):
                            if cell_idx < len(x_torch_new):
                                new_position = self.grab_sphere_position + offset
                                x_torch_new[cell_idx] = torch.tensor(new_position, 
                                                                   dtype=self.sim.x_torch.dtype, 
                                                                   device=self.sim.x_torch.device)
                        
                        self.sim.x_torch = x_torch_new.clone().detach().requires_grad_(True)
                        
            except Exception as e:
                print(f"Error updating grabbed cells: {e}")

    def grab_cells_in_sphere(self, sphere_center, sphere_radius):
        """Find and grab all cells within the specified sphere"""
        if not hasattr(self.sim, 'x') or len(self.sim.x) == 0:
            return [], []
        
        try:
            grabbed_indices = []
            offsets = []
            
            for i, cell_pos in enumerate(self.sim.x):
                # Calculate distance from cell to sphere center (using only X,Y,Z coordinates)
                pos_3d = cell_pos[:3] if len(cell_pos) > 3 else cell_pos
                center_3d = sphere_center[:3] if len(sphere_center) > 3 else sphere_center
                
                distance = np.linalg.norm(pos_3d - center_3d)
                
                if distance <= sphere_radius:
                    grabbed_indices.append(i)
                    # Store the offset from sphere center to cell
                    offset = pos_3d - center_3d
                    offsets.append(offset)
            
            return grabbed_indices, offsets
            
        except Exception as e:
            print(f"Error grabbing cells: {e}")
            return [], []

    def delete_cells_in_sphere(self):
        """Delete all cells within the ghost sphere"""
        if not self.grab_cells_mode or self.grab_sphere_position is None:
            return
        
        if not hasattr(self.parent_window, 'sim') or len(self.parent_window.sim.x) == 0:
            return
        
        try:
            sphere_center = self.grab_sphere_position
            sphere_radius = self.grab_sphere_radius
            
            # Find all cells within the sphere
            cells_to_delete = []
            
            for i, cell_pos in enumerate(self.parent_window.sim.x):
                # Calculate distance from cell to sphere center (using only X,Y,Z coordinates)
                pos_3d = cell_pos[:3] if len(cell_pos) > 3 else cell_pos
                center_3d = sphere_center[:3] if len(sphere_center) > 3 else sphere_center
                
                distance = np.linalg.norm(pos_3d - center_3d)
                
                if distance <= sphere_radius:
                    cells_to_delete.append(i)
            
            # Delete cells from highest index to lowest to avoid index shifting issues
            cells_to_delete.sort(reverse=True)
            
            for cell_idx in cells_to_delete:
                self.parent_window.sim.remove_cell(cell_idx)
            
            # Update visualization if cells were deleted
            if cells_to_delete:
                print(f"Deleted {len(cells_to_delete)} cells within ghost sphere")
                # Force visualization update
                self.update_visualization()
                
        except Exception as e:
            print(f"Error deleting cells in sphere: {e}")

    def start_grabbing(self):
        """Start grabbing cells at the current ghost sphere position"""
        if self.grab_cells_mode and self.grab_sphere_position is not None:
            self.grabbed_cells, self.grabbed_offsets = self.grab_cells_in_sphere(
                self.grab_sphere_position, self.grab_sphere_radius
            )
            self.grabbing = True

    def stop_grabbing(self):
        """Stop grabbing cells"""
        if self.grabbing:
            self.grabbing = False
            self.grabbed_cells = []
            self.grabbed_offsets = []

    def create_boundary_sphere(self):
        """Create a boundary sphere visualization using spherical markers"""
        try:
            # Create boundary sphere using a large semi-transparent marker
            # This is more reliable than mesh wireframes
            self.boundary_sphere = visuals.Markers(scaling=True, alpha=0.5, spherical=True)
            self.view.add(self.boundary_sphere)
            self.boundary_sphere.visible = False
            
        except Exception as e:
            print(f"Warning: Could not create boundary sphere: {e}")
            self.boundary_sphere = None

    def show_boundary_sphere(self, radius, center_pos=None):
        """Show the boundary sphere with specified radius and start auto-hide timer"""        
        if self.boundary_sphere is None:
            return
        
        try:
            # Set sphere position - boundary potential is calculated from origin (0,0,0)
            if center_pos is None:
                center_pos = [0.0, 0.0, 0.0]  # Boundary is centered at origin, not simulation center
            
            # Use markers approach with correct sizing
            # Size represents diameter, so diameter = 2 * radius
            sphere_size = radius * 2
            
            self.boundary_sphere.set_data(
                pos=np.array([center_pos]),
                edge_color=(0, 0.5, 1, 1.0),     # Solid blue edge
                face_color=(0.7, 0.9, 1, 0.1),  # Very light blue fill
                edge_width=3,                     # Visible edge for clarity
                size=sphere_size
            )
            
            # Make sphere visible
            self.boundary_sphere.visible = True
            
            # Start/restart the auto-hide timer
            self.start_boundary_sphere_timer()
            
        except Exception as e:
            print(f"Warning: Could not show boundary sphere: {e}")
            import traceback
            traceback.print_exc()

    def hide_boundary_sphere(self, event=None):
        """Hide the boundary sphere"""
        if self.boundary_sphere is not None:
            self.boundary_sphere.visible = False

    def start_boundary_sphere_timer(self):
        """Start/restart the 2-second timer to auto-hide the boundary sphere"""
        try:
            from vispy import app
            
            # Stop existing timer if running
            if self.boundary_sphere_timer is not None:
                self.boundary_sphere_timer.stop()
            
            # Create new timer for 2 seconds
            self.boundary_sphere_timer = app.Timer(interval=2.0, connect=self.hide_boundary_sphere, 
                                                 iterations=1, start=True)
            
        except Exception as e:
            print(f"Warning: Could not start boundary sphere timer: {e}")

# -------------------------------------------------
# Main VisPy 3D GUI class
# -------------------------------------------------
class Simulation3DWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.sim = Simulation3DGUI()
        
        # Recording functionality
        self.recording = False
        
        # Parameter tracking
        self.eta_val = 10  # Maps to 0.1
        self.lambda_vals = [100, 0, 0, 0]  # Maps to [1.0, 0.0, 0.0, 0.0]
        
        # Cell configuration
        self.ncells_val = 50
        self.init_mode = "random"
        
        # Spherical boundary
        self.boundary_enabled = False
        self.boundary_radius = 50.0  # Default boundary radius - larger than simulation expanse
        
        # Cell division
        self.division_enabled = False
        self.division_probability = 0.001  # Default division probability (1×10⁻³, corresponds to slider value 20)
        
        # Lambda constraint
        self.sum_constraint_enabled = True
        
        # Advanced settings
        self.render_delay = 2  # Reduced from 20 to 2 for better responsiveness
        self.simulation_step_counter = 0
        
        # Place cells mode
        self.place_cells_mode = False
        
        # Manipulate cells mode
        self.grab_cells_mode = False
        
        self.init_ui()
    
    def create_section_header(self, text):
        """Create a styled section header (kept for compatibility)"""
        header = QtWidgets.QLabel(text)
        header.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                font-size: 15px;
                font-weight: bold;
                padding: 8px 4px 4px 4px;
                margin: 4px 0px 2px 0px;
                border: none;
            }
        """)
        header.setAlignment(Qt.AlignmentFlag.AlignLeft)
        return header
    
    def create_collapsible_section(self, title, expanded=True):
        """Create a collapsible section with header and content area"""
        section_widget = QWidget()
        section_layout = QtWidgets.QVBoxLayout(section_widget)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(0)
        
        # Create header button
        header_button = QPushButton(title)
        header_button.setCheckable(True)
        header_button.setChecked(expanded)
        header_button.setStyleSheet("""
            QPushButton {
                color: #2c3e50;
                background-color: #ecf0f1;
                font-size: 14px;
                font-weight: bold;
                padding: 8px 12px;
                margin: 2px 0px;
                border: 1px solid #bdc3c7;
                border-radius: 4px;
                text-align: left;
            }
            QPushButton:hover {
                background-color: #d5dbdb;
            }
            QPushButton:checked {
                background-color: #3498db;
                color: white;
                border-color: #2980b9;
            }
        """)
        
        # Add expand/collapse indicator
        def update_button_text():
            indicator = "▼" if header_button.isChecked() else "▶"
            header_button.setText(f"{indicator} {title}")
        
        update_button_text()
        
        # Create content area
        content_widget = QWidget()
        content_layout = QtWidgets.QVBoxLayout(content_widget)
        content_layout.setContentsMargins(8, 4, 8, 8)
        content_layout.setSpacing(4)
        
        # Set initial visibility
        content_widget.setVisible(expanded)
        
        # Connect toggle functionality
        def toggle_section():
            is_expanded = header_button.isChecked()
            content_widget.setVisible(is_expanded)
            update_button_text()
        
        header_button.toggled.connect(toggle_section)
        
        # Add to section layout
        section_layout.addWidget(header_button)
        section_layout.addWidget(content_widget)
        
        return section_widget, content_layout

    def init_ui(self):
        self.setWindowTitle("3D Cell Dynamics Simulation - VisPy Enhanced")
        self.resize(1400, 900)
        self.setMinimumSize(1000, 700)
        
        # Modern styling
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            
            QWidget {
                background-color: transparent;
                color: #333333;
            }
            
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #ffffff, stop: 1 #f0f0f0);
                border: 3px solid #666666;
                border-radius: 8px;
                padding: 12px 20px;
                font-weight: bold;
                font-size: 14px;
                color: #333333;
                min-height: 20px;
                min-width: 100px;
                margin: 2px;
            }
            
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #6bb6ff, stop: 1 #4a90e2);
                border: 3px solid #2c5aa0;
                color: #ffffff;
            }
            
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #2c5aa0, stop: 1 #1e3f73);
                border: 3px solid #1a365d;
                color: #ffffff;
            }
            
            QPushButton[active="true"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #48d17a, stop: 1 #27ae60);
                border: 3px solid #1e8449;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[active="true"]:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #6dd5a3, stop: 1 #2ecc71);
                border: 3px solid #229954;
                color: #ffffff;
            }
            
            QPushButton:disabled {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #bdc3c7, stop: 1 #95a5a6);
                border: 3px solid #7f8c8d;
                color: #7f8c8d;
            }
            
            /* Checkable button styles */
            QPushButton:checked {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #e67e22, stop: 1 #d35400);
                border: 3px solid #a04000;
                color: white;
            }
            
            QPushButton:checked:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f39c12, stop: 1 #e67e22);
                border: 3px solid #d35400;
            }
            
            QPushButton:checked:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #d35400, stop: 1 #a04000);
                border: 3px solid #8b2500;
            }
            
            QCheckBox {
                font-size: 13px;
                color: #2c3e50;
                font-weight: bold;
                spacing: 8px;
                padding: 4px;
            }
            
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #3498db;
                border-radius: 4px;
                background-color: white;
            }
            
            QCheckBox::indicator:hover {
                border: 2px solid #5dade2;
                background-color: #ecf7ff;
            }
            
            QCheckBox::indicator:checked {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #3498db, stop: 1 #2980b9);
                border: 2px solid #2980b9;
            }
            
            QCheckBox::indicator:checked:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #5dade2, stop: 1 #3498db);
            }
            
            /* Specific button group styling */
            QPushButton[init_mode="random"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #48d17a, stop: 1 #27ae60);
                border: 3px solid #1e8449;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[init_mode="clustered"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f39c12, stop: 1 #e67e22);
                border: 3px solid #d35400;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[init_mode="sphere"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #9b59b6, stop: 1 #8e44ad);
                border: 3px solid #7d3c98;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[polarity_view="ABP"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f1948a, stop: 1 #e74c3c);
                border: 3px solid #a93226;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[polarity_view="PCP"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #7fb3d3, stop: 1 #3498db);
                border: 3px solid #1f618d;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[polarity_view="none"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #95a5a6, stop: 1 #7f8c8d);
                border: 3px solid #566573;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[place_cells="active"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f1c40f, stop: 1 #f39c12);
                border: 3px solid #d68910;
                color: #ffffff;
                font-weight: bold;
            }
            
            QPushButton[grab_cells="active"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #e74c3c, stop: 1 #c0392b);
                border: 3px solid #a93226;
                color: #ffffff;
                font-weight: bold;
            }
            
            QSlider::groove:horizontal {
                background-color: #ecf0f1;
                height: 6px;
                border-radius: 3px;
                border: 1px solid #bdc3c7;
            }
            
            QSlider::handle:horizontal {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #3498db, stop: 1 #2980b9);
                border: none;
                width: 18px;
                height: 18px;
                border-radius: 9px;
                margin: -6px 0;
            }
            
            QSlider::handle:horizontal:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #5dade2, stop: 1 #3498db);
            }
            
            QSlider::handle:horizontal:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #2980b9, stop: 1 #1f618d);
            }
            
            QLabel {
                color: #555555;
                font-size: 13px;
                font-weight: bold;
                padding: 2px 4px;
            }
        """)

        # Central widget and main layout
        central_widget = QWidget()
        main = QtWidgets.QHBoxLayout(central_widget)

        # LEFT: Control panel
        control_panel = QWidget()
        control_panel.setStyleSheet("""
            QWidget {
                background-color: #b8b8b8;
                border: none;
                border-radius: 8px;
                margin: 2px;
            }
        """)
        
        controls = QtWidgets.QVBoxLayout(control_panel)
        controls.setContentsMargins(12, 12, 12, 12)
        controls.setSpacing(8)
        
        scroll_area = QtWidgets.QScrollArea()
        scroll_widget = QWidget()
        scroll_layout = QtWidgets.QVBoxLayout(scroll_widget)
        scroll_layout.setContentsMargins(5, 5, 5, 5)
        scroll_layout.setSpacing(8)

        # Simulation Control Section
        sim_control_section, sim_control_layout = self.create_collapsible_section("SIMULATION CONTROL", True)
        scroll_layout.addWidget(sim_control_section)

        self.run_button = QPushButton("▶ Run 3D Simulation")
        self.run_button.setProperty("active", "false")
        self.run_button.clicked.connect(self.toggle_run)
        self.apply_button_group_styles([self.run_button], "active")
        sim_control_layout.addWidget(self.run_button)
        
        # Recording Section
        recording_section, recording_layout = self.create_collapsible_section("RECORDING", False)
        scroll_layout.addWidget(recording_section)

        self.record_button = QPushButton("⏺ Start Recording")
        self.record_button.setProperty("active", "false")
        self.record_button.clicked.connect(self.toggle_recording)
        self.apply_button_group_styles([self.record_button], "active")
        recording_layout.addWidget(self.record_button)

        self.export_button = QPushButton("Export Simulation Folder")
        self.export_button.clicked.connect(self.export_recording)
        self.export_button.setEnabled(False)
        self.apply_button_group_styles([self.export_button], "active")
        recording_layout.addWidget(self.export_button)

        self.recording_status = QtWidgets.QLabel("Recording: OFF")
        self.recording_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        recording_layout.addWidget(self.recording_status)
        
        # Cell Configuration Section
        cell_config_section, cell_config_layout = self.create_collapsible_section("CELL CONFIGURATION", False)
        scroll_layout.addWidget(cell_config_section)
        
        self.current_cells_label = QtWidgets.QLabel("Current Cells: 50")
        self.current_cells_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cell_config_layout.addWidget(self.current_cells_label)
        
        # Number of cells slider
        ncells_block, self.ncells_slider, self.ncells_label = self.create_config_slider(
            "Target Cells", 2, 500, 50, self.on_ncells_changed
        )
        cell_config_layout.addWidget(ncells_block)
        
        # Initialization mode buttons
        init_mode_widget = QWidget()
        init_mode_layout = QtWidgets.QVBoxLayout(init_mode_widget)
        
        self.random_button = QPushButton("Random")
        self.clustered_button = QPushButton("Clustered") 
        self.sphere_button = QPushButton("Sphere Surface")
        
        self.random_button.setCheckable(True)
        self.clustered_button.setCheckable(True)
        self.sphere_button.setCheckable(True)
        self.random_button.setChecked(True)
        
        self.random_button.clicked.connect(lambda: self.select_init_mode("random"))
        self.clustered_button.clicked.connect(lambda: self.select_init_mode("clustered"))
        self.sphere_button.clicked.connect(lambda: self.select_init_mode("sphere"))
        
        # Set initial properties for styling
        self.random_button.setProperty("init_mode", "random")
        self.clustered_button.setProperty("init_mode", "")
        self.sphere_button.setProperty("init_mode", "")
        
        # Apply individual button styles
        self.apply_button_group_styles([self.random_button, self.clustered_button, self.sphere_button], "init_mode")
        
        init_mode_layout.addWidget(self.random_button)
        init_mode_layout.addWidget(self.clustered_button)
        init_mode_layout.addWidget(self.sphere_button)
        
        self.apply_config_button = QPushButton("Apply Configuration")
        self.apply_config_button.clicked.connect(self.apply_cell_configuration)
        self.apply_button_group_styles([self.apply_config_button], "active")
        init_mode_layout.addWidget(self.apply_config_button)
        
        # Place cells mode button
        self.place_cells_button = QPushButton("🎯 Place Cells Mode")
        self.place_cells_button.setCheckable(True)
        self.place_cells_button.setChecked(False)
        self.place_cells_button.clicked.connect(self.toggle_place_cells_mode)
        
        # Set initial property for styling
        self.place_cells_button.setProperty("place_cells", "")
        
        # Apply individual button style
        self.apply_button_group_styles([self.place_cells_button], "place_cells")
        
        init_mode_layout.addWidget(self.place_cells_button)
        
        # Manipulate cells mode button
        self.grab_cells_button = QPushButton("🤏 Manipulate Cells Mode")
        self.grab_cells_button.setCheckable(True)
        self.grab_cells_button.setChecked(False)
        self.grab_cells_button.clicked.connect(self.toggle_grab_cells_mode)
        
        # Set initial property for styling
        self.grab_cells_button.setProperty("grab_cells", "")
        
        # Apply individual button style
        self.apply_button_group_styles([self.grab_cells_button], "grab_cells")
        
        init_mode_layout.addWidget(self.grab_cells_button)
        
        cell_config_layout.addWidget(init_mode_widget)
        
        # View Controls Section
        view_controls_section, view_controls_layout = self.create_collapsible_section("POLARITY VISUALIZATION", False)
        scroll_layout.addWidget(view_controls_section)
        
        # Polarity display toggle
        polarity_widget = QWidget()
        polarity_layout = QtWidgets.QVBoxLayout(polarity_widget)
        
        self.abp_button = QPushButton("Apicobasal (p)")
        self.pcp_button = QPushButton("Planar Cell (q)")
        self.no_polarity_button = QPushButton("None")
        
        self.abp_button.setCheckable(True)
        self.pcp_button.setCheckable(True) 
        self.no_polarity_button.setCheckable(True)
        self.abp_button.setChecked(True)
        
        self.abp_button.clicked.connect(lambda: self.select_polarity_view("ABP"))
        self.pcp_button.clicked.connect(lambda: self.select_polarity_view("PCP"))
        self.no_polarity_button.clicked.connect(lambda: self.select_polarity_view("none"))
        
        # Set initial properties for styling
        self.abp_button.setProperty("polarity_view", "ABP")
        self.pcp_button.setProperty("polarity_view", "")
        self.no_polarity_button.setProperty("polarity_view", "")
        
        # Apply individual button styles
        self.apply_button_group_styles([self.abp_button, self.pcp_button, self.no_polarity_button], "polarity_view")
        
        polarity_layout.addWidget(self.abp_button)
        polarity_layout.addWidget(self.pcp_button)
        polarity_layout.addWidget(self.no_polarity_button)
        
        view_controls_layout.addWidget(polarity_widget)
        
        # Parameter Controls Section
        sim_params_section, sim_params_layout = self.create_collapsible_section("SIMULATION PARAMETERS", False)
        scroll_layout.addWidget(sim_params_section)
        
        # Note about fixed dt
        dt_note = QtWidgets.QLabel("Time Step (dt): 0.2 (fixed)")
        dt_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dt_note.setStyleSheet("color: #7f8c8d; font-style: italic;")
        sim_params_layout.addWidget(dt_note)
        
        # Lambda 0
        l0_block, self.l0_slider, self.l0_label = self.create_parameter_slider(
            "λ₀ (Unpolarized)", 0, 100, 100, lambda v: self.on_lambda_changed(0, v), scale_factor=100.0
        )
        sim_params_layout.addWidget(l0_block)
        
        # Lambda 1
        l1_block, self.l1_slider, self.l1_label = self.create_parameter_slider(
            "λ₁ (ABP-Position)", 0, 100, 0, lambda v: self.on_lambda_changed(1, v), scale_factor=100.0
        )
        sim_params_layout.addWidget(l1_block)
        
        # Lambda 2  
        l2_block, self.l2_slider, self.l2_label = self.create_parameter_slider(
            "λ₂ (ABP-ABP)", 0, 100, 0, lambda v: self.on_lambda_changed(2, v), scale_factor=100.0
        )
        sim_params_layout.addWidget(l2_block)
        
        # Lambda 3
        l3_block, self.l3_slider, self.l3_label = self.create_parameter_slider(
            "λ₃ (PCP-Position)", 0, 100, 0, lambda v: self.on_lambda_changed(3, v), scale_factor=100.0
        )
        sim_params_layout.addWidget(l3_block)
        
        # Noise slider
        eta_block, self.eta_slider, self.eta_label = self.create_parameter_slider(
            "Noise (η)", 0, 50, 10, self.on_eta_changed, scale_factor=100.0
        )
        sim_params_layout.addWidget(eta_block)
        
        # Lambda constraints and direct input
        lambda_constraints_widget = QWidget()
        lambda_constraints_layout = QtWidgets.QVBoxLayout(lambda_constraints_widget)
        
        # Sum constraint checkbox
        self.sum_constraint_checkbox = QCheckBox("Enforce λ₀+λ₁+λ₂+λ₃ = 1 (adjust λ₁)")
        self.sum_constraint_checkbox.setChecked(True)  # Default enabled
        self.sum_constraint_checkbox.stateChanged.connect(self.on_sum_constraint_changed)
        lambda_constraints_layout.addWidget(self.sum_constraint_checkbox)
        
        # Direct lambda input
        from PyQt6.QtWidgets import QLineEdit, QLabel
        input_widget = QWidget()
        input_layout = QtWidgets.QHBoxLayout(input_widget)
        input_layout.setContentsMargins(0, 5, 0, 5)
        
        input_label = QLabel("Direct λ input:")
        input_label.setStyleSheet("font-weight: bold; color: #2c3e50;")
        input_layout.addWidget(input_label)
        
        self.lambda_input_field = QLineEdit()
        self.lambda_input_field.setPlaceholderText("e.g., 0.1,0.3,0.4,0.2")
        self.lambda_input_field.returnPressed.connect(self.apply_direct_lambda_input)
        input_layout.addWidget(self.lambda_input_field)
        
        apply_lambda_button = QPushButton("Apply")
        apply_lambda_button.clicked.connect(self.apply_direct_lambda_input)
        input_layout.addWidget(apply_lambda_button)
        
        lambda_constraints_layout.addWidget(input_widget)
        sim_params_layout.addWidget(lambda_constraints_widget)
        
        # Advanced Settings Section
        advanced_section, advanced_layout = self.create_collapsible_section("ADVANCED SETTINGS", False)
        scroll_layout.addWidget(advanced_section)
        
        # Render delay control
        render_delay_block, self.render_delay_slider, self.render_delay_label = self.create_config_slider(
            "Render Delay (steps)", 1, 20, 2, self.on_render_delay_changed
        )
        advanced_layout.addWidget(render_delay_block)
        
        # Render delay explanation
        render_delay_note = QtWidgets.QLabel("Higher values = faster simulation, less smooth visualization")
        render_delay_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        render_delay_note.setStyleSheet("color: #7f8c8d; font-style: italic; font-size: 11px;")
        advanced_layout.addWidget(render_delay_note)
        
        # Spherical Boundary Section
        boundary_section, boundary_layout = self.create_collapsible_section("SPHERICAL BOUNDARY", False)
        scroll_layout.addWidget(boundary_section)
        
        # Boundary enable/disable checkbox
        self.boundary_checkbox = QCheckBox("Enable Spherical Boundary")
        self.boundary_checkbox.setChecked(False)
        self.boundary_checkbox.stateChanged.connect(self.on_boundary_toggled)
        boundary_layout.addWidget(self.boundary_checkbox)
        
        # Boundary radius slider
        boundary_radius_block, self.boundary_radius_slider, self.boundary_radius_label = self.create_parameter_slider(
            "Boundary Radius", 500, 5000, 2500, self.on_boundary_radius_changed, scale_factor=100.0
        )
        boundary_layout.addWidget(boundary_radius_block)
        
        # Boundary explanation
        boundary_note = QtWidgets.QLabel("Confines cells within a spherical region. Disable for unlimited space.")
        boundary_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        boundary_note.setStyleSheet("color: #7f8c8d; font-style: italic; font-size: 11px;")
        boundary_layout.addWidget(boundary_note)
        
        # Cell Division Section
        division_section, division_layout = self.create_collapsible_section("CELL DIVISION", False)
        scroll_layout.addWidget(division_section)
        
        # Division enable/disable checkbox
        self.division_checkbox = QCheckBox("Enable Cell Division")
        self.division_checkbox.setChecked(False)
        self.division_checkbox.stateChanged.connect(self.on_division_toggled)
        division_layout.addWidget(self.division_checkbox)
        
        # Division probability slider
        division_prob_block, self.division_prob_slider, self.division_prob_label = self.create_division_probability_slider(
            "Division Probability", 0, 100, 20, self.on_division_probability_changed
        )
        division_layout.addWidget(division_prob_block)
        
        # Division explanation
        division_note = QtWidgets.QLabel("Probability per timestep that each cell will divide. Higher values = more proliferation.")
        division_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        division_note.setStyleSheet("color: #7f8c8d; font-style: italic; font-size: 11px;")
        division_layout.addWidget(division_note)
        
        scroll_layout.addStretch(1)
        
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        controls.addWidget(scroll_area)

        # RIGHT: VisPy 3D canvas
        self.vispy_widget = VisPy3DWidget(self.sim)
        
        # Set back-reference so simulation can check grabbing state
        self.sim.vispy_widget = self.vispy_widget
        
        # Set initial camera range
        self.set_initial_camera_view()
        
        # Assemble layout
        main.addWidget(control_panel)
        main.addWidget(self.vispy_widget)
        main.setStretch(0, 1)
        main.setStretch(1, 2)

        self.setCentralWidget(central_widget)

        # Timer for animation
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(50)  # 20 FPS
        
        # Refresh button styles to apply initial properties
        self.apply_button_group_styles([self.random_button, self.clustered_button, self.sphere_button], "init_mode")
        self.apply_button_group_styles([self.abp_button, self.pcp_button, self.no_polarity_button], "polarity_view")
        self.apply_button_group_styles([self.place_cells_button], "place_cells")
        self.apply_button_group_styles([self.grab_cells_button], "grab_cells")
        self.apply_button_group_styles([self.run_button, self.record_button], "active")
        self.apply_button_group_styles([self.export_button, self.apply_config_button], "active")
        
        # Initialize displays
        self.update_cell_count_display()

    def refresh_button_styles(self):
        """Refresh the styles of all buttons to apply property-based styling"""
        buttons = [
            self.random_button, self.clustered_button, self.sphere_button,
            self.abp_button, self.pcp_button, self.no_polarity_button,
            self.place_cells_button
        ]
        for button in buttons:
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def apply_button_group_styles(self, buttons, property_name):
        """Apply individual button styles based on properties"""
        base_style = """
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #ffffff, stop: 1 #f0f0f0);
                border: 3px solid #666666;
                border-radius: 8px;
                padding: 12px 20px;
                font-weight: bold;
                font-size: 14px;
                color: #333333;
                min-height: 20px;
                min-width: 100px;
                margin: 2px;
            }
            
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #6bb6ff, stop: 1 #4a90e2);
                border: 3px solid #2c5aa0;
                color: #ffffff;
            }
            
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #2c5aa0, stop: 1 #1e3f73);
                border: 3px solid #1a365d;
                color: #ffffff;
            }
        """
        
        style_map = {
            "init_mode": {
                "random": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #48d17a, stop: 1 #27ae60);
                    border: 3px solid #1e8449;
                    color: #ffffff;
                    font-weight: bold;
                """,
                "clustered": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #f39c12, stop: 1 #e67e22);
                    border: 3px solid #d35400;
                    color: #ffffff;
                    font-weight: bold;
                """,
                "sphere": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #9b59b6, stop: 1 #8e44ad);
                    border: 3px solid #7d3c98;
                    color: #ffffff;
                    font-weight: bold;
                """
            },
            "polarity_view": {
                "ABP": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #f1948a, stop: 1 #e74c3c);
                    border: 3px solid #a93226;
                    color: #ffffff;
                    font-weight: bold;
                """,
                "PCP": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #7fb3d3, stop: 1 #3498db);
                    border: 3px solid #1f618d;
                    color: #ffffff;
                    font-weight: bold;
                """,
                "none": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #95a5a6, stop: 1 #7f8c8d);
                    border: 3px solid #566573;
                    color: #ffffff;
                    font-weight: bold;
                """
            },
            "place_cells": {
                "active": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #f1c40f, stop: 1 #f39c12);
                    border: 3px solid #d68910;
                    color: #ffffff;
                    font-weight: bold;
                """
            },
            "grab_cells": {
                "active": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #e74c3c, stop: 1 #c0392b);
                    border: 3px solid #a93226;
                    color: #ffffff;
                    font-weight: bold;
                """
            },
            "active": {
                "true": """
                    background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                        stop: 0 #48d17a, stop: 1 #27ae60);
                    border: 3px solid #1e8449;
                    color: #ffffff;
                    font-weight: bold;
                """
            }
        }
        
        for button in buttons:
            property_value = button.property(property_name)
            if property_value and property_value in style_map.get(property_name, {}):
                active_style = base_style + """
                    QPushButton {
                        """ + style_map[property_name][property_value] + """
                    }
                """
                button.setStyleSheet(active_style)
            else:
                button.setStyleSheet(base_style)

    def create_config_slider(self, title, minv, maxv, init, on_change):
        """Create a configuration slider"""
        block = QWidget()
        v = QtWidgets.QVBoxLayout(block)

        lbl = QtWidgets.QLabel(f"{title}: {init}")
        lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(lbl)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(minv, maxv)
        sld.setValue(init)
        v.addWidget(sld)

        def _on_changed(val):
            lbl.setText(f"{title}: {val}")
            on_change(val)

        sld.valueChanged.connect(_on_changed)
        return block, sld, lbl

    def create_parameter_slider(self, title, minv, maxv, init, on_change, scale_factor=100.0):
        """Create a parameter slider with proper scaling"""
        block = QWidget()
        v = QtWidgets.QVBoxLayout(block)

        init_value = init / scale_factor
        lbl = QtWidgets.QLabel(f"{title}: {init_value:.3f}")
        lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(lbl)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(minv, maxv)
        sld.setValue(init)
        v.addWidget(sld)

        def _on_changed(val):
            value = val / scale_factor
            lbl.setText(f"{title}: {value:.3f}")
            on_change(val)

        sld.valueChanged.connect(_on_changed)
        return block, sld, lbl

    def create_division_probability_slider(self, title, minv, maxv, init, on_change):
        """Create a division probability slider with scientific notation display
        Scales linearly from 0 to 5×10⁻³ over 100 steps (0-100 slider range)"""
        block = QWidget()
        v = QtWidgets.QVBoxLayout(block)

        # Convert slider value to actual probability: slider_value * (5×10⁻³ / 100)
        # This gives us linear scaling from 0 to 5×10⁻³ over 100 steps
        max_probability = 5e-3  # 5×10⁻³
        init_value = init * max_probability / maxv  # Convert initial slider value to probability
        lbl = QtWidgets.QLabel(f"{title}: {init_value:.1e}")
        lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(lbl)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(minv, maxv)
        sld.setValue(init)
        v.addWidget(sld)

        def _on_changed(val):
            # Convert slider value to actual probability using linear scaling
            value = val * max_probability / maxv  # Linear scaling: 0-100 maps to 0 to 5×10⁻³
            lbl.setText(f"{title}: {value:.1e}")
            # Pass the actual probability value to the callback
            on_change(value)

        sld.valueChanged.connect(_on_changed)
        return block, sld, lbl

    def select_init_mode(self, mode):
        """Select initialization mode"""
        self.init_mode = mode
        
        # Update button checked states
        self.random_button.setChecked(mode == "random")
        self.clustered_button.setChecked(mode == "clustered") 
        self.sphere_button.setChecked(mode == "sphere")
        
        # Set properties for styling
        self.random_button.setProperty("init_mode", "random" if mode == "random" else "")
        self.clustered_button.setProperty("init_mode", "clustered" if mode == "clustered" else "")
        self.sphere_button.setProperty("init_mode", "sphere" if mode == "sphere" else "")
        
        # Apply button styles
        self.apply_button_group_styles([self.random_button, self.clustered_button, self.sphere_button], "init_mode")

    def select_polarity_view(self, polarity_type):
        """Select which polarity to display"""
        # Update button checked states
        self.abp_button.setChecked(polarity_type == "ABP")
        self.pcp_button.setChecked(polarity_type == "PCP")
        self.no_polarity_button.setChecked(polarity_type == "none")
        
        # Set properties for styling
        self.abp_button.setProperty("polarity_view", "ABP" if polarity_type == "ABP" else "")
        self.pcp_button.setProperty("polarity_view", "PCP" if polarity_type == "PCP" else "")
        self.no_polarity_button.setProperty("polarity_view", "none" if polarity_type == "none" else "")
        
        # Apply button styles
        self.apply_button_group_styles([self.abp_button, self.pcp_button, self.no_polarity_button], "polarity_view")
        
        # Update VisPy visualization
        self.vispy_widget.set_polarity_view(polarity_type)

    def on_ncells_changed(self, value):
        """Handle number of cells change"""
        self.ncells_val = value

    def on_eta_changed(self, value):
        """Handle noise change"""
        self.eta_val = value
        eta = value / 100.0
        self.sim.update_parameters(eta=eta)

    def on_render_delay_changed(self, value):
        """Handle render delay change"""
        self.render_delay = value
        # Reset counter to immediately apply new delay
        self.simulation_step_counter = 0

    def on_boundary_toggled(self, state):
        """Handle spherical boundary toggle"""
        self.boundary_enabled = state == 2  # Qt.CheckState.Checked = 2
        # Update simulation parameters
        if self.boundary_enabled:
            self.sim.sim_dict['bound_radius'] = self.boundary_radius
            # Show boundary sphere when enabled
            # IMPORTANT: The boundary potential is calculated from origin (0,0,0), not simulation center
            center_pos = [0.0, 0.0, 0.0]  # Boundary is centered at origin, not simulation center
            if hasattr(self.vispy_widget, 'show_boundary_sphere'):
                self.vispy_widget.show_boundary_sphere(self.boundary_radius, center_pos)
        else:
            self.sim.sim_dict['bound_radius'] = None
            # Hide boundary sphere when disabled
            if hasattr(self.vispy_widget, 'hide_boundary_sphere'):
                self.vispy_widget.hide_boundary_sphere()
        
        # Update model if it exists
        if self.sim.model_3d is not None:
            self.sim.model_3d.bound_radius = self.sim.sim_dict['bound_radius']

    def on_boundary_radius_changed(self, value):
        """Handle boundary radius change"""
        # Apply the scale factor (100.0) to get the actual radius value
        self.boundary_radius = value / 100.0
        # Update simulation if boundary is enabled
        if self.boundary_enabled:
            self.sim.sim_dict['bound_radius'] = self.boundary_radius
            if self.sim.model_3d is not None:
                self.sim.model_3d.bound_radius = self.boundary_radius
        
        # Show boundary sphere visualization when adjusting radius
        # IMPORTANT: The boundary potential is calculated from origin (0,0,0), not simulation center
        center_pos = [0.0, 0.0, 0.0]  # Boundary is centered at origin, not simulation center
        if hasattr(self.vispy_widget, 'show_boundary_sphere'):
            self.vispy_widget.show_boundary_sphere(self.boundary_radius, center_pos)

    def on_division_toggled(self, state):
        """Handle cell division toggle"""
        self.division_enabled = state == 2  # Qt.CheckState.Checked = 2
        # Update simulation parameters
        if self.division_enabled:
            self.sim.sim_dict['prolif_rate'] = self.division_probability
        else:
            self.sim.sim_dict['prolif_rate'] = 0.0
        
        # Update model if it exists
        if self.sim.model_3d is not None:
            self.sim.model_3d.prolif_rate = self.sim.sim_dict['prolif_rate']
            # Update beta array immediately if it exists
            if hasattr(self.sim.model_3d, 'beta') and self.sim.model_3d.beta is not None:
                if self.division_enabled:
                    self.sim.model_3d.beta[:] = self.division_probability
                else:
                    self.sim.model_3d.beta[:] = 0.0

    def on_division_probability_changed(self, value):
        """Handle division probability change"""
        self.division_probability = value
        # Update simulation if division is enabled
        if self.division_enabled:
            self.sim.sim_dict['prolif_rate'] = self.division_probability
            if self.sim.model_3d is not None:
                self.sim.model_3d.prolif_rate = self.division_probability
                # Update beta array immediately if it exists
                if hasattr(self.sim.model_3d, 'beta') and self.sim.model_3d.beta is not None:
                    self.sim.model_3d.beta[:] = self.division_probability

    def on_lambda_changed(self, idx, value):
        """Handle lambda parameter change with sum constraint"""
        old_value = self.lambda_vals[idx]
        self.lambda_vals[idx] = value
        
        # Apply sum constraint if enabled
        if self.sum_constraint_enabled:
            current_sum = sum(self.lambda_vals)
            adjustment = current_sum - 100
            
            if adjustment != 0:
                if idx != 1:  # Don't adjust λ₁ when it's changed directly
                    # Try to adjust λ₁ first
                    new_lambda1 = max(0, min(100, self.lambda_vals[1] - adjustment))
                    actual_adjustment = self.lambda_vals[1] - new_lambda1
                    self.lambda_vals[1] = new_lambda1
                    
                    # Update λ₁ slider and label
                    self.l1_slider.blockSignals(True)
                    self.l1_slider.setValue(int(new_lambda1))
                    self.l1_slider.blockSignals(False)
                    self.l1_label.setText(f"λ₁ (ABP-Position): {new_lambda1/100.0:.2f}")
                    
                    # If λ₁ couldn't absorb all the adjustment (i.e., it hit a boundary)
                    remaining_adjustment = adjustment - actual_adjustment
                    
                    if abs(remaining_adjustment) > 0.001:  # Still need to adjust other parameters
                        # Special case: if adjusting λ₂ or λ₃ and λ₁ is at 0, adjust the other one
                        if self.lambda_vals[1] == 0 and idx in [2, 3]:
                            other_idx = 3 if idx == 2 else 2  # λ₃ if adjusting λ₂, λ₂ if adjusting λ₃
                            new_other_val = max(0, min(100, self.lambda_vals[other_idx] - remaining_adjustment))
                            self.lambda_vals[other_idx] = new_other_val
                            
                            # Update the other slider and label
                            if other_idx == 2:
                                self.l2_slider.blockSignals(True)
                                self.l2_slider.setValue(int(new_other_val))
                                self.l2_slider.blockSignals(False)
                                self.l2_label.setText(f"λ₂ (ABP-ABP): {new_other_val/100.0:.2f}")
                            else:  # other_idx == 3
                                self.l3_slider.blockSignals(True)
                                self.l3_slider.setValue(int(new_other_val))
                                self.l3_slider.blockSignals(False)
                                self.l3_label.setText(f"λ₃ (PCP-Position): {new_other_val/100.0:.2f}")
                        else:
                            # Distribute remaining adjustment among λ₀, λ₂, λ₃ (excluding the one being changed)
                            other_indices = [i for i in [0, 2, 3] if i != idx]
                            other_sum = sum(self.lambda_vals[i] for i in other_indices)
                            
                            if other_sum > 0:
                                for i in other_indices:
                                    proportion = self.lambda_vals[i] / other_sum
                                    old_val = self.lambda_vals[i]
                                    new_val = max(0, min(100, old_val - remaining_adjustment * proportion))
                                    self.lambda_vals[i] = new_val
                                    
                                    # Update sliders and labels
                                    if i == 0:
                                        self.l0_slider.blockSignals(True)
                                        self.l0_slider.setValue(int(new_val))
                                        self.l0_slider.blockSignals(False)
                                        self.l0_label.setText(f"λ₀ (Unpolarized): {new_val/100.0:.2f}")
                                    elif i == 2:
                                        self.l2_slider.blockSignals(True)
                                        self.l2_slider.setValue(int(new_val))
                                        self.l2_slider.blockSignals(False)
                                        self.l2_label.setText(f"λ₂ (ABP-ABP): {new_val/100.0:.2f}")
                                    elif i == 3:
                                        self.l3_slider.blockSignals(True)
                                        self.l3_slider.setValue(int(new_val))
                                        self.l3_slider.blockSignals(False)
                                        self.l3_label.setText(f"λ₃ (PCP-Position): {new_val/100.0:.2f}")
                
                elif idx == 1:  # λ₁ was changed directly
                    # Distribute the adjustment among λ₀, λ₂, λ₃ proportionally
                    other_indices = [0, 2, 3]
                    other_sum = sum(self.lambda_vals[i] for i in other_indices)
                    
                    if other_sum > 0:
                        # Adjust other lambdas proportionally
                        for i in other_indices:
                            proportion = self.lambda_vals[i] / other_sum
                            old_val = self.lambda_vals[i]
                            new_val = max(0, min(100, old_val - adjustment * proportion))
                            self.lambda_vals[i] = new_val
                            
                            # Update sliders and labels
                            if i == 0:
                                self.l0_slider.blockSignals(True)
                                self.l0_slider.setValue(int(new_val))
                                self.l0_slider.blockSignals(False)
                                self.l0_label.setText(f"λ₀ (Unpolarized): {new_val/100.0:.2f}")
                            elif i == 2:
                                self.l2_slider.blockSignals(True)
                                self.l2_slider.setValue(int(new_val))
                                self.l2_slider.blockSignals(False)
                                self.l2_label.setText(f"λ₂ (ABP-ABP): {new_val/100.0:.2f}")
                            elif i == 3:
                                self.l3_slider.blockSignals(True)
                                self.l3_slider.setValue(int(new_val))
                                self.l3_slider.blockSignals(False)
                                self.l3_label.setText(f"λ₃ (PCP-Position): {new_val/100.0:.2f}")
        
        # Update simulation with new lambda values
        lambdas = [v / 100.0 for v in self.lambda_vals]
        self.sim.update_parameters(lambdas=lambdas)

    def apply_cell_configuration(self):
        """Apply cell configuration"""
        was_running = self.sim.running
        self.sim.running = False
        
        try:
            self.sim.reinitialize(int(self.ncells_val), self.init_mode)
            self.update_cell_count_display()
            self.vispy_widget.update_visualization()
            
            if was_running:
                self.sim.running = True
                self.run_button.setText("⏸ Pause")
                self.run_button.setProperty("active", True)
                
        except Exception as e:
            QMessageBox.critical(self, "Configuration Error", f"Failed to apply configuration:\n{str(e)}")

    def toggle_place_cells_mode(self):
        """Toggle place cells mode"""
        self.place_cells_mode = self.place_cells_button.isChecked()
        
        if self.place_cells_mode:
            # Disable manipulate cells mode if it's active
            if self.grab_cells_mode:
                self.grab_cells_button.setChecked(False)
                self.toggle_grab_cells_mode()
            
            self.place_cells_button.setText("🎯 Exit Place Mode")
            self.place_cells_button.setProperty("place_cells", "active")
            # Enable place cells mode in VisPy widget
            self.vispy_widget.set_place_cells_mode(True, self)
            # Pause simulation while placing cells
            if self.sim.running:
                self.sim.running = False
                self.run_button.setText("▶ Run 3D")
                self.run_button.setProperty("active", "false")
            # Apply button style
            self.apply_button_group_styles([self.place_cells_button], "place_cells")
        else:
            self.place_cells_button.setText("🎯 Place Cells Mode")
            self.place_cells_button.setProperty("place_cells", "")
            # Disable place cells mode in VisPy widget
            self.vispy_widget.set_place_cells_mode(False, None)
        
        # Apply button style
        self.apply_button_group_styles([self.place_cells_button], "place_cells")

    def toggle_grab_cells_mode(self):
        """Toggle manipulate cells mode"""
        self.grab_cells_mode = self.grab_cells_button.isChecked()
        
        if self.grab_cells_mode:
            # Disable place cells mode if it's active
            if self.place_cells_mode:
                self.place_cells_button.setChecked(False)
                self.toggle_place_cells_mode()
            
            self.grab_cells_button.setText("🤏 Exit Manipulate Mode")
            self.grab_cells_button.setProperty("grab_cells", "active")
            # Enable manipulate cells mode in VisPy widget
            self.vispy_widget.set_grab_cells_mode(True, self)
            # No need to pause simulation - grabbing works while running
            # Apply button style
            self.apply_button_group_styles([self.grab_cells_button], "grab_cells")
        else:
            self.grab_cells_button.setText("🤏 Manipulate Cells Mode")
            self.grab_cells_button.setProperty("grab_cells", "")
            # Disable manipulate cells mode in VisPy widget
            self.vispy_widget.set_grab_cells_mode(False, None)
        
        # Apply button style
        self.apply_button_group_styles([self.grab_cells_button], "grab_cells")

    def toggle_run(self):
        """Toggle simulation running state"""
        self.sim.running = not self.sim.running
        
        if self.sim.running:
            self.run_button.setText("⏸ Pause")
            self.run_button.setProperty("active", "true")
        else:
            self.run_button.setText("▶ Run 3D")
            self.run_button.setProperty("active", "false")
        
        # Apply button styling
        self.apply_button_group_styles([self.run_button], "active")

    def toggle_recording(self):
        """Toggle recording"""
        self.recording = not self.recording
        self.sim.recording = self.recording
        
        if self.recording:
            self.record_button.setText("⏹ Stop Recording")
            self.record_button.setProperty("active", "true")
            self.sim.recorded_positions = []
            self.sim.recorded_polarities_p = []
            self.sim.recorded_polarities_q = []
            self.sim.recorded_masks = []
            self.sim.recording_step_counter = 0  # Reset recording counter
            self.sim.recording_interval = self.render_delay  # Set recording interval to render_delay
            self.export_button.setEnabled(False)
            self.recording_status.setText("Recording: ON")
        else:
            self.record_button.setText("⏺ Start Recording")
            self.record_button.setProperty("active", "false")
            self.recording_status.setText(f"Recording: OFF ({len(self.sim.recorded_positions)} steps)")
            self.export_button.setEnabled(len(self.sim.recorded_positions) > 0)
        
        # Apply button styling
        self.apply_button_group_styles([self.record_button], "active")

    def export_recording(self):
        """Export recorded 3D data in folder format matching model_w_prolif.py"""
        if not self.sim.recorded_positions:
            QMessageBox.warning(self, "No Data", "No recording data to export!")
            return
        
        # Ask user for folder name
        folder_path = QFileDialog.getExistingDirectory(
            self, "Select Export Directory"
        )
        
        if not folder_path:
            return
            
        # Ask for simulation name
        from PyQt6.QtWidgets import QInputDialog
        folder_name, ok = QInputDialog.getText(
            self, "Simulation Name", 
            "Enter simulation folder name:",
            text=f"3d_simulation_{len(self.sim.recorded_positions)}_steps"
        )
        
        if not ok or not folder_name:
            return
            
        # Create full export path
        export_path = os.path.join(folder_path, folder_name)
        
        try:
            # Create the export directory
            os.makedirs(export_path, exist_ok=True)
            
            # Ensure all recorded data lists have the same length
            n_timesteps = len(self.sim.recorded_positions)
            if not (len(self.sim.recorded_masks) == n_timesteps and 
                   len(self.sim.recorded_polarities_p) == n_timesteps and
                   len(self.sim.recorded_polarities_q) == n_timesteps):
                raise ValueError("Inconsistent recording data lengths")
            
            # 1. Save data.npy - Format: (p_mask_lst, x_lst, p_lst, q_lst)
            recording_data = (
                self.sim.recorded_masks,        # p_mask_lst (may contain None values)
                self.sim.recorded_positions,    # x_lst
                self.sim.recorded_polarities_p, # p_lst
                self.sim.recorded_polarities_q  # q_lst
            )
            
            data_path = os.path.join(export_path, "data.npy")
            with open(data_path, 'wb') as f:
                pickle.dump(recording_data, f)
            
            # 2. Create sim_dict.json with current simulation parameters
            sim_dict_export = {
                'device': 'cuda',
                'dtype': 'torch.float32',  # Convert to string for JSON
                'dt': 0.2,  # Fixed time step
                'eta': float(self.sim.sim_dict.get('eta', 0.1)),
                'lambdas': [float(x) for x in self.sim.sim_dict.get('lambdas', [1.0, 0.0, 0.0, 0.0])],
                'yield_every': self.render_delay,  # Set to render_delay as requested
                'random_seed': 42,
                'yield_steps': len(self.sim.recorded_positions),
                'verbose': False,
                'notes': 'GUI 3D simulation export',
                'output_folder': folder_name,
                'max_cells': 10000,  # Maximum number of cells
                'prolif_delay': 0,  # Delay before cell proliferation starts
                'prolif_rate': float(self.sim.sim_dict.get('prolif_rate', 0.0)),
                'bound_radius': self.sim.sim_dict.get('bound_radius')  # None if no boundary, radius if active
            }
            
            sim_dict_path = os.path.join(export_path, "sim_dict.json")
            with open(sim_dict_path, 'w') as f:
                json.dump(sim_dict_export, f, indent=2)
                
            QMessageBox.information(self, "Export Successful", 
                f"3D recording exported to: {export_path}\n"
                f"Files created:\n"
                f"  • data.npy ({len(self.sim.recorded_positions)} timesteps)\n"
                f"  • sim_dict.json (simulation parameters)\n"
                f"Recording interval: every {self.render_delay} simulation steps")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export simulation:\n{str(e)}")

    def update_cell_count_display(self):
        """Update cell count display"""
        current_ncells = len(self.sim.x)
        self.current_cells_label.setText(f"Current 3D Cells: {current_ncells}")
        
    def set_initial_camera_view(self):
        """Set initial camera view range only once to preserve navigation"""
        if hasattr(self.vispy_widget, 'view') and len(self.sim.x) > 0:
            self.vispy_widget.view.camera.set_range(
                x=[0, self.sim.expanse],
                y=[0, self.sim.expanse], 
                z=[0, self.sim.expanse]
            )
    
    def on_sum_constraint_changed(self, state):
        """Handle sum constraint checkbox change"""
        self.sum_constraint_enabled = (state == Qt.CheckState.Checked.value)
        
    def apply_direct_lambda_input(self):
        """Apply direct lambda input from text field"""
        try:
            text = self.lambda_input_field.text().strip()
            if not text:
                return
                
            # Parse comma-separated values
            values = [float(x.strip()) for x in text.split(',')]
            
            if len(values) != 4:
                QMessageBox.warning(self, "Invalid Input", 
                    "Please enter exactly 4 lambda values separated by commas.\n"
                    "Example: 0.1,0.3,0.4,0.2")
                return
            
            # Check if values are reasonable (0 to 1.0)
            if any(v < 0 or v > 1.0 for v in values):
                QMessageBox.warning(self, "Invalid Range", 
                    "Lambda values should be between 0 and 1.0")
                return
            
            # Check sum constraint if enabled
            if self.sum_constraint_enabled and abs(sum(values) - 1.0) > 0.001:
                QMessageBox.warning(self, "Sum Constraint", 
                    f"With sum constraint enabled, lambda values must sum to 1.0\n"
                    f"Current sum: {sum(values):.3f}")
                return
            
            # Convert to slider values (multiply by 100)
            slider_values = [int(v * 100) for v in values]
            
            # Update sliders and values
            self.lambda_vals = slider_values
            
            # Block signals to prevent recursive updates
            self.l0_slider.blockSignals(True)
            self.l1_slider.blockSignals(True)
            self.l2_slider.blockSignals(True)
            self.l3_slider.blockSignals(True)
            
            # Set slider values
            self.l0_slider.setValue(slider_values[0])
            self.l1_slider.setValue(slider_values[1])
            self.l2_slider.setValue(slider_values[2])
            self.l3_slider.setValue(slider_values[3])
            
            # Re-enable signals
            self.l0_slider.blockSignals(False)
            self.l1_slider.blockSignals(False)
            self.l2_slider.blockSignals(False)
            self.l3_slider.blockSignals(False)
            
            # Update labels
            self.l0_label.setText(f"λ₀ (Unpolarized): {values[0]:.2f}")
            self.l1_label.setText(f"λ₁ (ABP-Position): {values[1]:.2f}")
            self.l2_label.setText(f"λ₂ (ABP-ABP): {values[2]:.2f}")
            self.l3_label.setText(f"λ₃ (PCP-Position): {values[3]:.2f}")
            
            # Update simulation
            self.sim.update_parameters(lambdas=values)
            
            # Clear input field
            self.lambda_input_field.clear()
            
            QMessageBox.information(self, "Success", 
                f"Lambda values updated:\nλ₀={values[0]:.2f}, λ₁={values[1]:.2f}, "
                f"λ₂={values[2]:.2f}, λ₃={values[3]:.2f}")
                
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", 
                "Please enter valid numbers separated by commas.\n"
                "Example: 0.1,0.3,0.4,0.2")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to apply lambda values:\n{str(e)}")

    def update_simulation(self):
        """Update simulation and visualization with render delay"""
        if self.sim.running:
            # Run multiple simulation steps based on render delay
            for _ in range(self.render_delay):
                self.sim.step()
                self.simulation_step_counter += 1
            
        # Update VisPy visualization (only every render_delay steps)
        self.vispy_widget.update_visualization()
        
        if self.recording and len(self.sim.recorded_positions) > 0:
            self.recording_status.setText(f"Recording: ON ({len(self.sim.recorded_positions)} steps)")
            
        self.update_cell_count_display()

# -------------------------------------------------
# Main Application
# -------------------------------------------------
def main():
    # Set up VisPy to use a specific backend
    vispy.use('PyQt6')
    
    app = QApplication(sys.argv)
    
    # Show welcome dialog
    welcome = WelcomeDialog3D()
    if welcome.exec() != QDialog.DialogCode.Accepted:
        return
    
    # Create and show main window
    window = Simulation3DWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == '__main__':
    main()

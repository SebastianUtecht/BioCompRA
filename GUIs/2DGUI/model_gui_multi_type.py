import sys
import numpy as np
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import animation
import matplotlib.animation as manimation
from scipy.spatial import cKDTree
device = "cuda" if torch.cuda.is_available() else "cpu"
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QPushButton, QSlider, QFileDialog, QMessageBox, QCheckBox, QScrollArea, QDialog, QVBoxLayout, QHBoxLayout, QTextEdit, QTextBrowser
import PyQt6.QtWidgets as QtWidgets
from PyQt6.QtCore import QTimer
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter, QPainterPath, QBrush, QColor, QRegion
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

# -------------------------------------------------
# Custom rounded widget for matplotlib canvas
# -------------------------------------------------
class RoundedWidget(QWidget):
    def __init__(self, radius=8, border_width=2, border_color="#999999", bg_color="#d8d8d8"):
        super().__init__()
        self.radius = radius
        self.border_width = border_width
        self.border_color = QColor(border_color)
        self.bg_color = QColor(bg_color)
        # Set attribute to enable OpenGL rendering for smoother graphics
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        
    def resizeEvent(self, event):
        # Don't use mask - let CSS handle the clipping for smoother results
        super().resizeEvent(event)
        
    def paintEvent(self, event):
        painter = QPainter(self)
        # Enable high-quality anti-aliasing
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.VerticalSubpixelPositioning, True)
        painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering, True)
        
        # Clear the background first
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        
        # Draw background with high quality
        painter.setBrush(QBrush(self.bg_color))
        painter.setPen(Qt.PenStyle.NoPen)
        rect = self.rect()
        painter.drawRoundedRect(rect.x(), rect.y(), rect.width(), rect.height(), self.radius, self.radius)
        
        # Draw border with high quality
        if self.border_width > 0:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            pen = painter.pen()
            pen.setColor(self.border_color)
            pen.setWidth(self.border_width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            # Adjust rect for border width to center the border
            border_rect = self.rect().adjusted(
                self.border_width//2, self.border_width//2,
                -self.border_width//2, -self.border_width//2
            )
            painter.drawRoundedRect(border_rect.x(), border_rect.y(), border_rect.width(), border_rect.height(), self.radius, self.radius)

# -------------------------------------------------
# Your helper functions (slightly refactored)
# -------------------------------------------------
def numpy_to_torch(arr, dtype=torch.float32, requires_grad=False):
    return torch.tensor(arr, device=device, dtype=dtype, requires_grad=requires_grad)

def torch_to_numpy(tensor):
    return tensor.detach().cpu().numpy()

def find_potential_neighbours(x, k=20, distance_upper_bound=np.inf, workers=-1):
    detached_x = torch_to_numpy(x)
    tree = cKDTree(detached_x)
    d, idx = tree.query(detached_x, k + 1, distance_upper_bound=distance_upper_bound, workers=workers)
    return d[:, 1:], idx[:, 1:]

def get_voronoi_mask(dists, dx):
    # Handle edge case with no neighbors
    if dists.shape[1] == 0:
        return torch.zeros_like(dists, dtype=torch.float32)

    with torch.no_grad():
        dx = dx * dists[:, :, None]
        midpoint_dists = dists / 2
        C_to_midpoint = ((dx / 2)[:,:,None] - dx[:, None])
        dists_to_midpoints = torch.sum(C_to_midpoint ** 2, dim=3)
        dists_to_midpoints = torch.sqrt(dists_to_midpoints)
        dists_to_midpoints += 1000 * torch.eye(dists_to_midpoints.shape[1], dtype=dists_to_midpoints.dtype, device=device)[None, :]
        voronoi_mask = dists_to_midpoints < midpoint_dists[:,:,None]
        voronoi_mask = torch.sum(voronoi_mask, dim=2) == 0
    return voronoi_mask.float()

def get_distances(x):
    # Ensure we don't ask for more neighbors than we have cells
    n_cells = x.shape[0]
    k = min(30, n_cells - 1)  # At most n_cells - 1 neighbors (excluding self)
    
    if k <= 0:
        # If we have only 1 or 0 cells, return minimal data
        dists = torch.zeros((n_cells, 1), device=device, dtype=torch.float32)
        dx = torch.zeros((n_cells, 1, 2), device=device, dtype=torch.float32)
        idx = torch.zeros((n_cells, 1), device=device, dtype=torch.int32)
        return dists, dx, idx
    
    dists, idx = find_potential_neighbours(x, k=k, distance_upper_bound=np.inf)
    dists = numpy_to_torch(dists, dtype=torch.float32, requires_grad=False)
    idx = numpy_to_torch(idx, dtype=torch.int32, requires_grad=False)
    
    # Ensure all indices are valid
    idx = torch.clamp(idx, 0, n_cells - 1)
    
    full_neighbor_list = x[idx]
    dx = x[:, None, :] - full_neighbor_list
    voronoi_mask = get_voronoi_mask(dists, dx)
    sort_idx = torch.argsort(voronoi_mask.int(), dim=1, descending=True)
    voronoi_mask = torch.gather(voronoi_mask, 1, sort_idx)
    dx = torch.gather(dx, 1, sort_idx[:, :, None].expand(-1, -1, 2))
    idx = torch.gather(idx, 1, sort_idx)
    m = torch.max(torch.sum(voronoi_mask, dim=1)) + 1
    m = int(m.item())
    voronoi_mask = voronoi_mask[:, :m]
    dx = dx[:, :m]
    idx = idx[:, :m]
    dists = torch.sqrt(torch.sum(dx**2, dim=2))
    dx = dx / dists[:,:,None]
    return dists, dx, idx

def potential(dists, dx, p, l, idx, cell_types, lambda_matrix, mu=1):
    """
    Calculate potential with type-specific interactions
    lambda_matrix: 2x2x2 tensor where lambda_matrix[type_i, type_j] = [lambda0, lambda1]
    """
    # Handle case with no neighbors
    if idx.shape[1] == 0 or idx.shape[0] == 0:
        return torch.zeros_like(dists)
    
    # Ensure indices are valid
    n_cells = cell_types.shape[0]
    idx = torch.clamp(idx, 0, n_cells - 1)
    
    # Get cell types for interacting pairs
    types_i = cell_types[:, None].expand(cell_types.shape[0], idx.shape[1])
    types_j = cell_types[idx]
    
    # Get appropriate lambda values based on cell type pairs
    l_interactions = lambda_matrix[types_i, types_j]  # Shape: [N_cells, N_neighbors, 2]
    
    pi = p[:, None, :].expand(p.shape[0], idx.shape[1], 2)
    pj = p[idx]
    S1 = torch.sum(pi * pj, dim=2) - (torch.sum(pi * dx, dim=2) * torch.sum(pj * dx, dim=2))
    S_tot = l_interactions[:,:,0] + l_interactions[:,:,1] * S1
    V = torch.exp(-dists) - S_tot * torch.exp(-dists / mu)
    return V

# When cells are pushed out of expanse we need to apply boundary conditions
# If cells are outside the expanse we add something to the potential
def bc(x, expanse):
    # Get the current positions
    x_pos = x[:, 0]
    y_pos = x[:, 1]

    # Calculate the potential
    V_add = 0
    if torch.any(x_pos < 0):
        V_add += 10 * torch.sum((-x_pos[x_pos < 0])**2)
    if torch.any(x_pos > expanse):
        V_add += 10 * torch.sum((x_pos[x_pos > expanse] - expanse)**2)
    if torch.any(y_pos < 0):
        V_add += 10 * torch.sum((-y_pos[y_pos < 0])**2)  
    if torch.any(y_pos > expanse):
        V_add += 10 * torch.sum((y_pos[y_pos > expanse] - expanse)**2)

    return V_add

def update(x, p, cell_types, lambda_matrix, expanse, dt=0.01, eta=0.1, mu=5):
    # Handle case with very few cells
    if x.shape[0] <= 1:
        # With 0 or 1 cells, there's no interaction, just apply noise
        with torch.no_grad():
            if x.shape[0] > 0:
                x += eta * torch.empty(x.shape, device=device).normal_() * np.sqrt(dt)
                p += eta * torch.empty(p.shape, device=device).normal_() * np.sqrt(dt)
                p /= torch.linalg.norm(p, dim=1)[:, None]
        return x, p
    
    dists, dx, idx = get_distances(x)
    V = potential(dists, dx, p, None, idx, cell_types, lambda_matrix, mu)
    V *= get_voronoi_mask(dists, dx)
    V_sum = torch.sum(V)
    V_add = bc(x, expanse)
    V_sum += V_add  
    V_sum.backward()
    with torch.no_grad():
        x += -dt * x.grad + eta * torch.empty(x.shape, device=device).normal_() * np.sqrt(dt)
        p += -dt * p.grad + eta * torch.empty(p.shape, device=device).normal_() * np.sqrt(dt)
        x.grad.zero_()
        p.grad.zero_()
        p /= torch.linalg.norm(p, dim=1)[:, None]
    return x, p


# -------------------------------------------------
# Multi-type Simulation class
# -------------------------------------------------
class Simulation:
    def __init__(self, ncells=50, expanse=30, init_mode="random"):
        # Initialize cells based on the specified mode
        x, p = self.initialize_cells(ncells, expanse, init_mode)
        
        self.x = numpy_to_torch(x, requires_grad=True)
        self.p = numpy_to_torch(p, requires_grad=True)
        
        # Cell types: 0 or 1
        self.cell_types = torch.zeros(ncells, dtype=torch.long, device=device)
        
        # Lambda matrix: [type_i, type_j] -> [lambda0, lambda1]
        # Initialize with default values
        self.lambda_matrix = torch.zeros((2, 2, 2), dtype=torch.float32, device=device)
        self.lambda_matrix[0, 0] = torch.tensor([0.0, 1.0])  # Type 0 - Type 0
        self.lambda_matrix[0, 1] = torch.tensor([0.0, 1.0])  # Type 0 - Type 1
        self.lambda_matrix[1, 0] = torch.tensor([0.0, 1.0])  # Type 1 - Type 0
        self.lambda_matrix[1, 1] = torch.tensor([0.0, 1.0])  # Type 1 - Type 1
        
        self.running = False
        self.dt = 0.2
        self.eta = 0.0
        self.mu = 2
        self.expanse = expanse
        
        # Cell division parameters
        self.division_prob_type0 = 0.0  # Probability per timestep for type 0 cells
        self.division_prob_type1 = 0.0  # Probability per timestep for type 1 cells

    def initialize_cells(self, ncells, expanse, init_mode):
        """Initialize cell positions and polarities based on the specified mode"""
        if init_mode == "random":
            # Random distribution throughout the expanse
            x = np.random.rand(ncells, 2) * expanse
            p = np.random.normal(size=(ncells, 2))
            
        elif init_mode == "clustered":
            # Clustered around the center with adaptive radius
            center = expanse / 2
            
            # Adaptive cluster radius based on number of cells
            # For few cells, keep it compact; for many cells, allow it to spread more
            # Base radius scales with sqrt of number of cells to maintain density
            min_radius = expanse * 0.05  # Minimum cluster size (5% of expanse)
            max_radius = expanse * 0.35  # Maximum cluster size (35% of expanse)
            
            # Scale radius based on cell count - more cells = larger cluster
            # Using sqrt to keep reasonable density
            scale_factor = np.sqrt(ncells / 100.0)  # Normalize to 100 cells as baseline
            cluster_radius = min_radius + (max_radius - min_radius) * min(scale_factor, 1.0)
            
            # Generate positions in a circular cluster around the center
            angles = np.random.uniform(0, 2*np.pi, ncells)
            radii = np.random.uniform(0, cluster_radius, ncells)
            # Use square root for more uniform distribution within circle
            radii = np.sqrt(radii / cluster_radius) * cluster_radius
            
            x = np.zeros((ncells, 2))
            x[:, 0] = center + radii * np.cos(angles)
            x[:, 1] = center + radii * np.sin(angles)
            
            # Ensure cells stay within bounds
            x = np.clip(x, 0, expanse)
            
            # Random polarities
            p = np.random.normal(size=(ncells, 2))
            
        elif init_mode == "circle":
            # Arranged in a circle with polarities pointing inward
            center = expanse / 2
            
            # Adaptive circle radius based on number of cells
            # Calculate radius to maintain reasonable spacing between cells
            min_radius = expanse * 0.1   # Minimum circle radius (10% of expanse)
            max_radius = expanse * 0.45  # Maximum circle radius (45% of expanse)
            
            # Calculate circumference needed for reasonable cell spacing
            # Assume each cell needs about 1 unit of arc length for good spacing
            desired_circumference = ncells * 1.0
            desired_radius = desired_circumference / (2 * np.pi)
            
            # Scale the desired radius to fit within our bounds
            circle_radius = np.clip(desired_radius, min_radius, max_radius)
            
            # For very few cells, use a smaller minimum radius to keep them closer
            if ncells <= 3:
                circle_radius = max(min_radius * 0.5, expanse * 0.05)
            
            # Distribute cells evenly around a circle
            angles = np.linspace(0, 2*np.pi, ncells, endpoint=False)
            
            x = np.zeros((ncells, 2))
            x[:, 0] = center + circle_radius * np.cos(angles)
            x[:, 1] = center + circle_radius * np.sin(angles)
            
            # Set polarities to point inward (toward center)
            p = np.zeros((ncells, 2))
            p[:, 0] = -np.cos(angles)  # Negative because we want inward
            p[:, 1] = -np.sin(angles)
            
        else:
            raise ValueError(f"Unknown initialization mode: {init_mode}")
        
        # Normalize polarities
        p /= np.linalg.norm(p, axis=1)[:, None]
        
        return x, p

    def step(self):
        if not self.running:
            return
        
        # Apply physics update
        self.x, self.p = update(self.x, self.p, self.cell_types, self.lambda_matrix, 
                               self.expanse, dt=self.dt, eta=self.eta, mu=self.mu)
        
        # Apply cell division
        self.apply_cell_division()

    def add_cell(self, pos, cell_type=0):
        with torch.no_grad():
            pos_t = numpy_to_torch(np.array([pos]), requires_grad=False)
            dir_t = numpy_to_torch(np.random.normal(size=(1, 2)), requires_grad=False)
            dir_t /= torch.linalg.norm(dir_t)
            type_t = torch.tensor([cell_type], dtype=torch.long, device=device)

            # Detach old vars so they won't keep old graph
            new_x = torch.cat([self.x.detach(), pos_t])
            new_p = torch.cat([self.p.detach(), dir_t])
            new_types = torch.cat([self.cell_types, type_t])

            # Re-enable grad
            self.x = new_x.clone().detach().requires_grad_(True)
            self.p = new_p.clone().detach().requires_grad_(True)
            self.cell_types = new_types

    def move_cell(self, idx, pos):
        with torch.no_grad():
            new_x = self.x.detach().clone()
            new_x[idx] = torch.tensor(pos, device=device, dtype=torch.float32)
            self.x = new_x.clone().detach().requires_grad_(True)

    def remove_cell(self, idx):
        with torch.no_grad():
            mask = torch.ones(self.x.shape[0], dtype=bool, device=device)
            mask[idx] = False
            self.x = self.x[mask].detach().clone().requires_grad_(True)
            self.p = self.p[mask].detach().clone().requires_grad_(True)
            self.cell_types = self.cell_types[mask]

    def update_lambda(self, type_i, type_j, lambda0, lambda1):
        """Update lambda values for interaction between type_i and type_j"""
        with torch.no_grad():
            self.lambda_matrix[type_i, type_j, 0] = lambda0
            self.lambda_matrix[type_i, type_j, 1] = lambda1

    def update_eta(self, new_eta):
        with torch.no_grad():
            self.eta = new_eta

    def update_division_prob(self, cell_type, new_prob):
        """Update division probability for a specific cell type"""
        with torch.no_grad():
            if cell_type == 0:
                self.division_prob_type0 = new_prob
            elif cell_type == 1:
                self.division_prob_type1 = new_prob

    def apply_cell_division(self):
        """Apply cell division based on division probabilities (adapted from model_3D.py)"""
        if self.x.shape[0] == 0:
            return
        
        # Create beta tensor for division probabilities for each cell
        beta = torch.zeros(self.x.shape[0], device=device, dtype=torch.float32)
        beta[self.cell_types == 0] = self.division_prob_type0
        beta[self.cell_types == 1] = self.division_prob_type1
        
        # If division probabilities are negligible, no division occurs
        if torch.sum(beta) < 1e-8:
            return
        
        # Generate random numbers for each cell and find division events
        draw = torch.empty_like(beta).uniform_()
        events = draw < beta
        
        if torch.sum(events) == 0:
            return
        
        with torch.no_grad():
            # Find cells that will divide
            idx = torch.nonzero(events)[:, 0]
            
            # Get parent cell data
            x0 = self.x[idx, :]
            p0 = self.p[idx, :]
            types0 = self.cell_types[idx]
            
            # Create random displacement vector for new cells with larger minimum distance
            # Use a minimum distance of 0.5 to prevent cells from being too close
            min_distance = 0.5
            max_distance = 1.5
            
            # Generate random angles and distances
            angles = torch.rand(len(idx), device=device) * 2 * np.pi
            distances = torch.rand(len(idx), device=device) * (max_distance - min_distance) + min_distance
            
            # Create displacement vectors
            move = torch.stack([
                distances * torch.cos(angles),
                distances * torch.sin(angles)
            ], dim=1)
            
            # Place new cells near parents with safe distance
            x0 = x0 + move
            
            # Ensure new positions stay within bounds with margin
            margin = 1.0
            x0 = torch.clamp(x0, margin, self.expanse - margin)
            
            # Append new cell data to the system state
            new_x = torch.cat((self.x.detach(), x0))
            new_p = torch.cat((self.p.detach(), p0))
            new_types = torch.cat((self.cell_types, types0))
            
            # Update simulation state
            self.x = new_x.clone().requires_grad_(True)
            self.p = new_p.clone().requires_grad_(True)
            self.cell_types = new_types

    def reinitialize(self, ncells, init_mode):
        """Reinitialize the simulation with new cell configuration"""
        x, p = self.initialize_cells(ncells, self.expanse, init_mode)
        
        with torch.no_grad():
            self.x = numpy_to_torch(x, requires_grad=True)
            self.p = numpy_to_torch(p, requires_grad=True)
             
            # Reset cell types to all type 0
            self.cell_types = torch.zeros(ncells, dtype=torch.long, device=device)

# -------------------------------------------------
# Welcome Dialog class
# -------------------------------------------------
class WelcomeDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cell Dynamics Simulation - User Guide")
        
        # Make dialog responsive to screen size
        from PyQt6.QtWidgets import QApplication
        screen = QApplication.primaryScreen().availableGeometry()
        dialog_width = min(900, int(screen.width() * 0.7))
        dialog_height = min(700, int(screen.height() * 0.8))
        self.resize(dialog_width, dialog_height)
        self.setMinimumSize(600, 400)
        
        self.setModal(True)
        
        layout = QVBoxLayout()
        
        # Create scrollable text area using QTextBrowser for link support
        from PyQt6.QtWidgets import QTextBrowser
        text_area = QTextBrowser()
        text_area.setReadOnly(True)
        text_area.setOpenExternalLinks(True)  # Enable automatic link opening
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
        
        # Welcome text with all functionality explained
        welcome_text = """
<h1 style='color: #2c3e50; text-align: center;'>Cellular polarity based adhesion model</h1>
<h3 style='color: #34495e;'>Welcome! This simulation allows you to explore a simple 2D version of the cellular polarity based adhesion model
first presented in <a href="https://doi.org/10.7554/eLife.38407"> Nissen et al.</a></h3>

<h3 style='color: #2c3e50;'>Model Description</h3>
<ul>
<li><b>Interaction:</b> Cells interact pairwise with their neighbours through the potential </li>
<center>V<sub>ij</sub>(r) = exp(-r<sub>ij</sub>) - S<sub>ij</sub>exp(-r<sub>ij</sub>/β)</center>
<p>where r<sub>ij</sub> is the distance between cells i and j, and S<sub>ij</sub> = λ₀ + λ₁(p&#770;<sub>i</sub> × r&#770;<sub>ij</sub>) &#8226; (p&#770;<sub>j</sub> × r&#770;<sub>ij</sub>)
p<sub>i</sub> describes the apicobasal polarities of the cell i. λ₀ governs how much of the interaction between cells are unpolar with no preferred direction, and λ₁ governs the polarized interactions.
As a baseline λ₀ + λ₁ = 1 such that the relaxation distance between cells is well-defined.</p>
<li><b>Neighbors:</b> Cells only interact with their Voronoi neighbors</li>
<li><b>Dynamics:</b> The simulation assumes overdamped Langevin dynamics. </li>
</ul>


<h3 style='color: #2c3e50;'>Basic Simulation Controls</h3>
<ul>
<li><b>▶ Run/⏸ Pause Button:</b> Start or pause the simulation</li>
<li><b>Left Click (Empty Space):</b> Add a new cell at the clicked location</li>
<li><b>Left Click + Drag:</b> Select and move cells around</li>
<li><b>Right Click (On Cell):</b> Remove the clicked cell</li>
<li><b>Mouse Wheel (While Dragging):</b> Rotate the polarity (green arrow) of the selected cell</li>
</ul>

<h3 style='color: #2c3e50;'>Cell Configuration</h3>
<ul>
<li><b>Current Cells Display:</b> Shows the live count of cells in the simulation
  <ul>
    <li>Single-type mode: Shows total cell count</li>
    <li>Multi-type mode: Shows total count and breakdown by type (🔵 Type 0 | 🔴 Type 1)</li>
  </ul>
</li>
<li><b>Target Cells Slider:</b> Set the desired number of cells for configuration (1-200)</li>
<li><b>Initial Distribution:</b> Choose how cells are initially placed:
  <ul>
    <li><b>Random:</b> Cells distributed randomly throughout the simulation area</li>
    <li><b>Clustered:</b> Cells clustered together around the center (radius adapts to cell count for optimal density)</li>
    <li><b>Circle (Inward):</b> Cells arranged in a circle with polarities pointing toward the center (radius adapts for proper spacing)</li>
  </ul>
</li>
<li><b>Apply Configuration:</b> Apply the selected settings to reinitialize the simulation</li>
</ul>

<h3 style='color: #2c3e50;'>Recording System</h3>
<ul>
<li><b>⏺ Start/⏹ Stop Recording:</b> Record cell positions, polarities, and types over time</li>
<li><b>Export Recording:</b> Save recorded data as .npy file with format tuple(cell_types, positions, polarities), where each entry in the tuple is a list of len(recorded timesteps)</li>
<li><b>Export Video:</b> Save recorded data as .mp4 video file (or .gif if ffmpeg unavailable) showing the simulation dynamics</li>
<li><b>Recording Status:</b> Shows current state and number of recorded timesteps</li>
<li><b>Note:</b> Cell interaction is disabled during recording to ensure data consistency</li>
</ul>

<h3 style='color: #2c3e50;'>Multi-Type Cell System</h3>
<ul>
<li><b>Enable Multi-Type:</b> Toggle between single-type and multi-type cell systems</li>
<li><b>🔵 Type 0 / 🔴 Type 1 Buttons:</b> Choose which cell type to spawn when clicking</li>
<li><b>Cell Colors:</b> Blue cells = Type 0, Red cells = Type 1</li>
<li><b>Type-Specific Interactions:</b> Different lambda parameters for each cell type pair</li>
</ul>

<h3 style='color: #2c3e50;'>Parameter Controls</h3>
<ul>
<li><b>Noise (η):</b> Controls noise strength. Higher values increase random motion.</li>
<li><b>Cell Division:</b> Controls the probability of cell division per timestep (0-0.2, with 1000 fine steps).
  <ul>
    <li>New cells spawn very close to parent cells with similar polarity</li>
    <li>Single-type mode: One slider controls all cells</li>
    <li>Multi-type mode: Separate sliders for each cell type</li>
  </ul>
</li>
<li><b>Lambda Parameters (λ₀, λ₁):</b> Control cell-cell interaction as described in the model description.</li>
<li><b>Sum = 1 Constraints:</b> Ensure λ₀ + λ₁ = 1. Can be toggled off for experimentation.</li>
<li><b>Multi-Type Lambda Controls:</b> Separate parameters for:
  <ul>
    <li>Type 0 ↔ Type 0 interactions</li>
    <li>Type 0 ↔ Type 1 interactions</li>
    <li>Type 1 ↔ Type 1 interactions</li>
  </ul>
</li>
</ul>


<h3 style='color: #2c3e50;'>Tips for Use</h3>
<ul>
<li><b>Start Simple:</b> Begin with single-type mode to understand basic dynamics</li>
<li><b>Cell Configuration:</b> Try different initial cell distributions to see how they affect the simulation</li>
<li><b>Circle Configuration:</b> Use the circle configuration with inward polarities to study radial patterns</li>
<li><b>Cell Division:</b> Start with low division probabilities (0.001-0.01) for gradual growth; higher values (0.05-0.1) for faster population dynamics</li>
<li><b>Parameter Exploration:</b> Try different λ values to see various behaviors</li>
<li><b>Recording:</b> Use recording to capture interesting dynamics for analysis</li>
<li><b>Multi-Type Experiments:</b> Enable multi-type to study interaction between different cell populations</li>
<li><b>Noise Effects:</b> Add noise to make the simulation more realistic</li>
</ul>
        """
        
        text_area.setHtml(welcome_text)
        layout.addWidget(text_area)
        
        # Button layout
        button_layout = QHBoxLayout()
        
        # Start simulation button
        start_button = QPushButton("Start Simulation")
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
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #2980b9, stop: 1 #1f618d);
            }
        """)
        start_button.clicked.connect(self.accept)
        
        # Show again checkbox
        show_again_checkbox = QCheckBox("Show this guide on startup")
        show_again_checkbox.setChecked(True)
        show_again_checkbox.setStyleSheet("""
            QCheckBox {
                font-size: 12px;
                color: #555;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border: 2px solid #bdc3c7;
                border-radius: 3px;
                background-color: white;
            }
            QCheckBox::indicator:checked {
                background-color: #3498db;
                border: 2px solid #2980b9;
            }
        """)
        
        button_layout.addWidget(show_again_checkbox)
        button_layout.addStretch()
        button_layout.addWidget(start_button)
        
        layout.addLayout(button_layout)
        self.setLayout(layout)

# -------------------------------------------------
# GUI class
# -------------------------------------------------
class SimulationWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.sim = Simulation()
        self.selected_cell = None
        
        # Recording functionality
        self.recording = False
        self.recorded_positions = []  # List of numpy arrays, one per timestep
        self.recorded_polarities = []  # List of numpy arrays, one per timestep
        self.recorded_cell_types = []  # List of numpy arrays, one per timestep
        
        # Multi-type functionality
        self.multi_type_mode = False
        self.selected_spawn_type = 0  # Type of cell to spawn when clicking
        
        # Cell configuration
        self.ncells_val = 50  # Default number of cells
        self.init_mode = "random"  # Default initialization mode
        
        # Cell division variables
        self.division_val = 0
        self.division_scale = 1000.0
        self.division0_val = 0
        self.division0_scale = 1000.0
        self.division1_val = 0
        self.division1_scale = 1000.0
        
        # Sum constraint tracking for lambda pairs
        self.sum_constraints = {}  # Track which slider pairs should sum to 1
        self.original_sum_constraint = True  # For original lambda sliders
        
        self.init_ui()
    
    def create_section_header(self, text):
        """Create a styled section header"""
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

    def init_ui(self):
        self.setWindowTitle("Advanced Cell Dynamics Simulation - Multi-Type")
        self.resize(1200, 800)  # Default size, but allow resizing
        self.setMinimumSize(800, 600)  # Set minimum size for usability
        
        # Modern light theme styling for control panel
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
            
            QPushButton[spawn_type="0"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #7fb3d3, stop: 1 #3498db);
                color: #ffffff;
                border: 3px solid #1f618d;
                font-weight: bold;
            }
            
            QPushButton[spawn_type="1"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f1948a, stop: 1 #e74c3c);
                color: #ffffff;
                border: 3px solid #a93226;
                font-weight: bold;
            }
            
            QSlider::groove:horizontal {
                background-color: #c8c8c8;
                height: 4px;
                border-radius: 2px;
                border: 1px solid #b0b0b0;
            }
            
            QSlider::handle:horizontal {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #5ba0f2, stop: 1 #4a90e2);
                border: none;
                width: 14px;
                height: 14px;
                border-radius: 7px;
                margin: -5px 0;
            }
            
            QSlider::handle:horizontal:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #6bb0ff, stop: 1 #5ba0f2);
            }
            
            QSlider::sub-page:horizontal {
                background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 0,
                    stop: 0 #4a90e2, stop: 1 #357abd);
                border-radius: 2px;
            }
            
            QLabel {
                color: #555555;
                font-size: 13px;
                font-weight: bold;
                padding: 2px 4px;
            }
            
            QCheckBox {
                color: #555555;
                font-size: 13px;
                font-weight: bold;
                spacing: 6px;
            }
            
            QCheckBox::indicator {
                width: 12px;
                height: 12px;
                border: 1px solid #999999;
                border-radius: 2px;
                background-color: #f0f0f0;
            }
            
            QCheckBox::indicator:checked {
                background-color: #4a90e2;
                border: none;
            }
            
            QCheckBox::indicator:checked:hover {
                background-color: #5ba0f2;
                border: none;
            }
            
            QScrollArea {
                background-color: transparent;
                border: none;
                border-radius: 4px;
                padding: 2px;
            }
            
            QScrollArea QWidget {
                background-color: transparent;
            }
            
            QScrollBar:vertical {
                background-color: #c8c8c8;
                width: 8px;
                border-radius: 4px;
                margin: 0;
                border: 1px solid #b0b0b0;
            }
            
            QScrollBar::handle:vertical {
                background-color: #888888;
                border-radius: 4px;
                min-height: 20px;
                margin: 1px;
                border: none;
            }
            
            QScrollBar::handle:vertical:hover {
                background-color: #4a90e2;
            }
            
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
                height: 0px;
            }
        """)

        # ---- central widget + main horizontal layout ----
        central_widget = QWidget()
        main = QtWidgets.QHBoxLayout(central_widget)   # 2 columns: left controls, right plot

        # ---- LEFT: control panel ----
        control_panel = QWidget()
        control_panel.setStyleSheet("""
            QWidget {
                background-color: #b8b8b8;
                border: none;
                border-radius: 8px;
                margin: 2px;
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
            
            QPushButton[spawn_type="0"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #7fb3d3, stop: 1 #3498db);
                color: #ffffff;
                border: 3px solid #1f618d;
                font-weight: bold;
            }
            
            QPushButton[spawn_type="1"] {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f1948a, stop: 1 #e74c3c);
                color: #ffffff;
                border: 3px solid #a93226;
                font-weight: bold;
            }
        """)
        controls = QtWidgets.QVBoxLayout(control_panel)
        controls.setContentsMargins(12, 12, 12, 12)
        controls.setSpacing(8)
        
        # Create a scroll area for the controls to handle overflow
        scroll_area = QtWidgets.QScrollArea()
        scroll_widget = QWidget()
        scroll_layout = QtWidgets.QVBoxLayout(scroll_widget)
        scroll_layout.setContentsMargins(5, 5, 5, 5)
        scroll_layout.setSpacing(8)

        # Simulation Control Section
        scroll_layout.addWidget(self.create_section_header("SIMULATION CONTROL"))

        # Start/Stop button
        self.run_button = QPushButton("Run")
        self.run_button.setProperty("active", False)
        self.run_button.clicked.connect(self.toggle_run)
        scroll_layout.addWidget(self.run_button)
        
        # Recording Section
        scroll_layout.addWidget(self.create_section_header("RECORDING"))

        # Recording button
        self.record_button = QPushButton("Start Recording")
        self.record_button.setProperty("active", False)
        self.record_button.clicked.connect(self.toggle_recording)
        scroll_layout.addWidget(self.record_button)

        # Export button
        self.export_button = QPushButton("Export Recording (.npy)")
        self.export_button.clicked.connect(self.export_recording)
        self.export_button.setEnabled(False)  # Initially disabled
        scroll_layout.addWidget(self.export_button)
        
        # Export MP4 button
        self.export_mp4_button = QPushButton("Export Video (.mp4/.gif)")
        self.export_mp4_button.clicked.connect(self.export_recording_mp4)
        self.export_mp4_button.setEnabled(False)  # Initially disabled
        scroll_layout.addWidget(self.export_mp4_button)

        # Recording status label
        self.recording_status = QtWidgets.QLabel("Recording: OFF")
        self.recording_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recording_status.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                font-size: 10px;
                font-weight: bold;
                padding: 4px;
                margin: 2px 0px;
            }
        """)
        font = self.recording_status.font()
        font.setPointSize(10)
        self.recording_status.setFont(font)
        scroll_layout.addWidget(self.recording_status)
        
        # Cell Configuration Section
        scroll_layout.addWidget(self.create_section_header("CELL CONFIGURATION"))
        
        # Current cell count display (live)
        self.current_cells_label = QtWidgets.QLabel("Current Cells: 50")
        self.current_cells_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.current_cells_label.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                font-size: 14px;
                font-weight: bold;
                padding: 8px;
                margin: 4px 0px;
                background-color: rgba(52, 152, 219, 0.1);
                border: 2px solid #3498db;
                border-radius: 6px;
            }
        """)
        scroll_layout.addWidget(self.current_cells_label)
        
        # Number of cells slider for configuration
        ncells_block, self.ncells_slider, self.ncells_label, self.ncells_val, self.ncells_scale = self.create_config_slider("Target Cells", 1, 200, 50, self.on_ncells_changed, scale_for_label=1.0)
        scroll_layout.addWidget(ncells_block)
        
        # Initialization mode buttons
        init_mode_widget = QWidget()
        init_mode_layout = QtWidgets.QVBoxLayout(init_mode_widget)
        init_mode_layout.setContentsMargins(0, 0, 0, 0)
        init_mode_layout.setSpacing(4)
        
        init_mode_label = QtWidgets.QLabel("Initial Distribution:")
        init_mode_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        init_mode_label.setStyleSheet("""
            QLabel {
                color: #555555;
                font-size: 12px;
                font-weight: bold;
                padding: 2px 4px;
            }
        """)
        init_mode_layout.addWidget(init_mode_label)
        
        # Create initialization mode buttons
        self.init_mode = "random"  # Default mode
        self.random_button = QPushButton("Random")
        self.clustered_button = QPushButton("Clustered")
        self.circle_button = QPushButton("Circle (Inward)")
        
        self.random_button.setCheckable(True)
        self.clustered_button.setCheckable(True)
        self.circle_button.setCheckable(True)
        self.random_button.setChecked(True)  # Default selection
        
        self.random_button.clicked.connect(lambda: self.select_init_mode("random"))
        self.clustered_button.clicked.connect(lambda: self.select_init_mode("clustered"))
        self.circle_button.clicked.connect(lambda: self.select_init_mode("circle"))
        
        init_mode_layout.addWidget(self.random_button)
        init_mode_layout.addWidget(self.clustered_button)
        init_mode_layout.addWidget(self.circle_button)
        
        # Apply configuration button
        self.apply_config_button = QPushButton("Apply Configuration")
        self.apply_config_button.clicked.connect(self.apply_cell_configuration)
        self.apply_config_button.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f39c12, stop: 1 #e67e22);
                color: #ffffff;
                border: 3px solid #d68910;
                font-weight: bold;
                padding: 8px 16px;
                margin: 4px 2px;
            }
            QPushButton:hover {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #f7dc6f, stop: 1 #f39c12);
                border: 3px solid #b7950b;
            }
            QPushButton:pressed {
                background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                    stop: 0 #e67e22, stop: 1 #d35400);
                border: 3px solid #a04000;
            }
        """)
        init_mode_layout.addWidget(self.apply_config_button)
        
        scroll_layout.addWidget(init_mode_widget)
        
        # Multi-Type Controls Section
        scroll_layout.addWidget(self.create_section_header("MULTI-TYPE CONTROLS"))

        # Multi-type controls
        self.multi_type_button = QPushButton("Enable Multi-Type")
        self.multi_type_button.setProperty("active", False)
        self.multi_type_button.clicked.connect(self.toggle_multi_type)
        scroll_layout.addWidget(self.multi_type_button)

        # Cell type selection (initially hidden)
        self.type_selection_widget = QWidget()
        type_layout = QtWidgets.QHBoxLayout(self.type_selection_widget)
        type_layout.addWidget(QtWidgets.QLabel("Spawn Type:"))
        self.type0_button = QPushButton("🔵 Type 0")
        self.type1_button = QPushButton("🔴 Type 1")
        self.type0_button.setCheckable(True)
        self.type1_button.setCheckable(True)
        self.type0_button.setChecked(True)
        self.type0_button.setProperty("spawn_type", "0")
        self.type1_button.setProperty("spawn_type", "")
        self.type0_button.clicked.connect(lambda: self.select_spawn_type(0))
        self.type1_button.clicked.connect(lambda: self.select_spawn_type(1))
        type_layout.addWidget(self.type0_button)
        type_layout.addWidget(self.type1_button)
        self.type_selection_widget.setVisible(False)
        scroll_layout.addWidget(self.type_selection_widget)

        # Multi-type lambda controls (initially hidden)
        self.multi_lambda_widget = QWidget()
        multi_lambda_layout = QtWidgets.QVBoxLayout(self.multi_lambda_widget)
        multi_lambda_layout.setContentsMargins(0, 0, 0, 0)  # Remove extra margins
        multi_lambda_layout.setSpacing(6)  # Moderate spacing between groups
        
        # Add lambda header to the multi-type widget
        multi_lambda_layout.addWidget(self.create_section_header("LAMBDA PARAMETERS"))
        
        # Create lambda sliders for each interaction type
        self.lambda_sliders = {}
        self.lambda_labels = {}
        self.sum_constraint_checkboxes = {}
        
        interactions = [
            ("Type 0 ↔ Type 0", 0, 0),
            ("Type 0 ↔ Type 1", 0, 1),  # This will handle both 0-1 and 1-0
            ("Type 1 ↔ Type 1", 1, 1)
        ]
        
        for title, type_i, type_j in interactions:
            interaction_widget = QWidget()
            interaction_layout = QtWidgets.QVBoxLayout(interaction_widget)
            interaction_layout.setContentsMargins(5, 5, 5, 5)  # Add some padding
            interaction_layout.setSpacing(4)  # Tight spacing within each interaction group
            
            # Title
            title_label = QtWidgets.QLabel(title)
            title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title_font = title_label.font()
            title_font.setPointSize(12)  # Larger font
            title_font.setBold(True)
            title_label.setFont(title_font)
            interaction_layout.addWidget(title_label)
            
            # Lambda 0 and Lambda 1 sliders
            l0_block, l0_slider, l0_label, _, _ = self.create_lambda_slider(f"λ₀", 0, 100, 0, type_i, type_j, 0)
            l1_block, l1_slider, l1_label, _, _ = self.create_lambda_slider(f"λ₁", 0, 100, 100, type_i, type_j, 1)
            
            # Sum constraint checkbox
            sum_checkbox = QCheckBox("Sum = 1")  # Shorter text
            sum_checkbox.setChecked(True)  # Default to enforcing sum constraint
            sum_checkbox.stateChanged.connect(lambda state, ti=type_i, tj=type_j: self.on_sum_constraint_changed(ti, tj, state))
            
            interaction_layout.addWidget(l0_block)
            interaction_layout.addWidget(l1_block)
            interaction_layout.addWidget(sum_checkbox)
            
            self.lambda_sliders[(type_i, type_j)] = (l0_slider, l1_slider)
            self.lambda_labels[(type_i, type_j)] = (l0_label, l1_label)
            self.sum_constraint_checkboxes[(type_i, type_j)] = sum_checkbox
            self.sum_constraints[(type_i, type_j)] = True  # Default to True
            
            multi_lambda_layout.addWidget(interaction_widget)
            
            # Add separator between interaction groups (except for the last one)
            if (type_i, type_j) != (1, 1):  # Still works since (1,1) is the last one
                separator = QtWidgets.QFrame()
                separator.setFrameShape(QtWidgets.QFrame.Shape.HLine)
                separator.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
                separator.setMaximumHeight(1)
                multi_lambda_layout.addWidget(separator)
        
        self.multi_lambda_widget.setVisible(False)
        scroll_layout.addWidget(self.multi_lambda_widget)

        # Helper function to format values in scientific notation
        def format_scientific(value):
            """Format a value in scientific notation like 1.23 × 10⁻³"""
            if value == 0:
                return "0"
            import math
            exponent = int(math.floor(math.log10(abs(value))))
            mantissa = value / (10 ** exponent)
            
            # Use superscript unicode characters for exponent
            superscripts = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
            exp_str = str(exponent).translate(superscripts)
            
            return f"{mantissa:.2f} × 10{exp_str}"

        # helper to create a labeled slider block (label centered above)
        def add_labeled_slider(title: str, minv: int, maxv: int, init: int, on_change, scale_for_label=100.0, use_scientific=False):
            block = QWidget()
            v = QtWidgets.QVBoxLayout(block)
            v.setContentsMargins(0, 0, 0, 0)

            # Format initial label text
            init_value = init/scale_for_label
            if use_scientific and init_value != 0:
                init_text = f"{title}: {format_scientific(init_value)}"
            else:
                init_text = f"{title}: {init_value:.2f}"

            lbl = QtWidgets.QLabel(init_text)
            lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            f = lbl.font(); f.setPointSize(14); f.setBold(True); lbl.setFont(f)
            v.addWidget(lbl)

            sld = QSlider(Qt.Orientation.Horizontal)
            sld.setRange(minv, maxv)
            sld.setValue(init)
            sld.setTickInterval(1)
            sld.setSingleStep(1)
            v.addWidget(sld)

            # wrap the user callback to also update the label text
            def _on_changed(val):
                value = val/scale_for_label
                if use_scientific and value != 0:
                    lbl.setText(f"{title}: {format_scientific(value)}")
                else:
                    lbl.setText(f"{title}: {value:.2f}")
                on_change(val)

            sld.valueChanged.connect(_on_changed)
            return block, sld, lbl, init, scale_for_label

        # Eta slider (noise)
        eta_block, self.eta_slider, self.eta_label, self.eta_val, self.eta_scale = add_labeled_slider("Noise (η)", 0, 100, 0, self.on_eta_slider_changed, scale_for_label=100.0)

        # Original lambda sliders (visible by default)
        l0_block, self.l0_slider, self.l0_label, self.l0_val, self.l0_scale = add_labeled_slider("λ₀", 0, 100, 0, self.on_l0_slider_changed, scale_for_label=100.0)
        l1_block, self.l1_slider, self.l1_label, self.l1_val, self.l1_scale = add_labeled_slider("λ₁", 0, 100, 100, self.on_l1_slider_changed, scale_for_label=100.0)

        # Add sum constraint checkbox for original sliders
        self.original_sum_checkbox = QCheckBox("Enforce Sum = 1")  # Shorter text
        self.original_sum_checkbox.setChecked(True)
        self.original_sum_checkbox.stateChanged.connect(self.on_original_sum_constraint_changed)

        # Store references to original lambda widgets
        self.original_lambda_widgets = [l0_block, l1_block, self.original_sum_checkbox]
        
        # Add noise section
        scroll_layout.addWidget(self.create_section_header("NOISE PARAMETERS"))
        scroll_layout.addWidget(eta_block)
        
        # Cell Division Section
        scroll_layout.addWidget(self.create_section_header("CELL DIVISION"))
        
        # Division probability sliders (single-type mode)
        div_block, self.division_slider, self.division_label, self.division_val, self.division_scale = add_labeled_slider("Division Prob", 0, 1000, 0, self.on_division_slider_changed, scale_for_label=200000.0, use_scientific=True)
        self.original_division_widgets = [div_block]
        scroll_layout.addWidget(div_block)
        
        # Multi-type division controls (initially hidden)
        self.multi_division_widget = QWidget()
        multi_division_layout = QtWidgets.QVBoxLayout(self.multi_division_widget)
        multi_division_layout.setContentsMargins(0, 0, 0, 0)
        multi_division_layout.setSpacing(6)
        
        # Type 0 division slider
        div0_block, self.division0_slider, self.division0_label, self.division0_val, self.division0_scale = add_labeled_slider("🔵 Type 0 Division", 0, 1000, 0, lambda val: self.on_type_division_changed(0, val), scale_for_label=200000.0, use_scientific=True)
        multi_division_layout.addWidget(div0_block)
        
        # Type 1 division slider
        div1_block, self.division1_slider, self.division1_label, self.division1_val, self.division1_scale = add_labeled_slider("🔴 Type 1 Division", 0, 1000, 0, lambda val: self.on_type_division_changed(1, val), scale_for_label=200000.0, use_scientific=True)
        multi_division_layout.addWidget(div1_block)
        
        self.multi_division_widget.setVisible(False)
        scroll_layout.addWidget(self.multi_division_widget)
        
        # Add lambda section header (always visible above sliders)
        self.lambda_header = self.create_section_header("LAMBDA PARAMETERS")
        scroll_layout.addWidget(self.lambda_header)
        
        # Add lambda widgets (these will be hidden/shown based on multi-type mode)
        scroll_layout.addWidget(l0_block)
        scroll_layout.addWidget(l1_block)
        scroll_layout.addWidget(self.original_sum_checkbox)
        scroll_layout.addStretch(1)  # push controls to the top
        
        # Setup scroll area
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        # Add scroll area to main controls layout
        controls.addWidget(scroll_area)
        
        # Center all contents vertically
        scroll_layout.setAlignment(Qt.AlignmentFlag.AlignTop)  # Align to top instead of center

        # ---- RIGHT: Matplotlib canvas ----
        self.fig, self.ax = plt.subplots()  # Let layout handle sizing
        self.fig.patch.set_facecolor('#f0f0f0')  # Set figure background to match unclicked button color
        self.ax.set_facecolor('#f0f0f0')  # Set axes background to match unclicked button color
        self.fig.tight_layout(pad=0.1)   # Small padding to respect rounded corners
        self.ax.margins(0.02)  # Small margins to ensure content doesn't touch edges
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_aspect('equal', adjustable='box')

        self.canvas = FigureCanvas(self.fig)
        # Set size policy to expand with available space
        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, 
                                  QtWidgets.QSizePolicy.Policy.Expanding)
        
        # Create a rounded container widget for the canvas
        canvas_container = RoundedWidget(radius=8, border_width=2, border_color="#999999", bg_color="#f0f0f0")
        
        # Create layout for the container
        canvas_layout = QtWidgets.QVBoxLayout(canvas_container)
        canvas_layout.setContentsMargins(4, 4, 4, 4)  # Small margins to account for rounded corners
        canvas_layout.addWidget(self.canvas)
        
        # Set the canvas to have no background so container shows through
        self.canvas.setStyleSheet("""
            background: transparent; 
            border: none;
            border-radius: 8px;
        """)

        # initial artists
        positions = torch_to_numpy(self.sim.x)
        cell_types = self.sim.cell_types.cpu().numpy()
        colors = ['blue' if t == 0 else 'red' for t in cell_types]
        self.scat = self.ax.scatter(*positions.T, s=400, alpha=0.5, c=colors)
        
        # Only create arrows if lambda1 > 0 (initially lambda1 = 1.0, so arrows are shown)
        should_show_arrows = (self.l1_val / self.l1_scale) > 0
        if should_show_arrows:
            self.quiver = self.ax.quiver(*positions.T, *torch_to_numpy(self.sim.p).T,
                                        color='darkgreen', scale=8, width=0.003, alpha=0.7)
        else:
            self.quiver = None
        self.ax.set_xlim(0, self.sim.expanse)
        self.ax.set_ylim(0, self.sim.expanse)

        # ---- assemble the two columns ----
        main.addWidget(control_panel)   # left column
        main.addWidget(canvas_container)     # right column (use container instead of canvas)

        # make left wider: ~1/3, right ~2/3 for better space utilization
        main.setStretch(0, 1)
        main.setStretch(1, 2)

        self.setCentralWidget(central_widget)

        # events
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)

        # timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(30)
        
        # Initialize cell count displays
        self.update_cell_count_display()
        self.update_target_cell_slider_only(self.sim.x.shape[0])

    def create_lambda_slider(self, title: str, minv: int, maxv: int, init: int, type_i: int, type_j: int, lambda_idx: int):
        """Create a lambda slider for a specific interaction type"""
        block = QWidget()
        v = QtWidgets.QVBoxLayout(block)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)  # Tight spacing

        lbl = QtWidgets.QLabel(f"{title}: {init/100.0:.2f}")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        f = lbl.font(); f.setPointSize(12); f.setBold(True); lbl.setFont(f)  # Larger and bold font
        v.addWidget(lbl)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(minv, maxv)
        sld.setValue(init)
        sld.setTickInterval(1)
        sld.setSingleStep(1)
        sld.setMinimumHeight(20)  # Ensure minimum height for usability
        v.addWidget(sld)

        # Connect to lambda update function
        def _on_changed(val):
            lbl.setText(f"{title}: {val/100.0:.2f}")
            self.on_lambda_changed(type_i, type_j, lambda_idx, val/100.0)

        sld.valueChanged.connect(_on_changed)
        return block, sld, lbl, init, 100.0

    def create_config_slider(self, title: str, minv: int, maxv: int, init: int, on_change, scale_for_label=1.0):
        """Create a configuration slider (similar to labeled slider but for configuration)"""
        block = QWidget()
        v = QtWidgets.QVBoxLayout(block)
        v.setContentsMargins(0, 0, 0, 0)

        lbl = QtWidgets.QLabel(f"{title}: {int(init/scale_for_label)}")
        lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        f = lbl.font(); f.setPointSize(14); f.setBold(True); lbl.setFont(f)
        v.addWidget(lbl)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(minv, maxv)
        sld.setValue(init)
        sld.setTickInterval(1)
        sld.setSingleStep(1)
        v.addWidget(sld)

        # wrap the user callback to also update the label text
        def _on_changed(val):
            lbl.setText(f"{title}: {int(val/scale_for_label)}")
            on_change(val)

        sld.valueChanged.connect(_on_changed)
        return block, sld, lbl, init, scale_for_label

    def select_init_mode(self, mode):
        """Select the initialization mode"""
        self.init_mode = mode
        
        # Update button states
        self.random_button.setChecked(mode == "random")
        self.clustered_button.setChecked(mode == "clustered")
        self.circle_button.setChecked(mode == "circle")
        
        # Update button properties for styling
        for btn, btn_mode in [(self.random_button, "random"), 
                              (self.clustered_button, "clustered"), 
                              (self.circle_button, "circle")]:
            btn.setProperty("active", str(mode == btn_mode).lower())
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def on_ncells_changed(self, value):
        """Handle number of cells slider change"""
        self.ncells_val = value
        # No immediate action - wait for apply button

    def apply_cell_configuration(self):
        """Apply the current cell configuration settings"""
        # Stop the simulation first
        was_running = self.sim.running
        self.sim.running = False
        
        # Apply the new configuration
        ncells = int(self.ncells_val)
        init_mode = self.init_mode
        
        try:
            self.sim.reinitialize(ncells, init_mode)
            
            # If in multi-type mode, maintain that state
            if self.multi_type_mode:
                # Reset spawn type selection to maintain consistency
                self.select_spawn_type(self.selected_spawn_type)
            
            # Update the plot
            self.update_plot_after_config_change()
            
            # Update both displays
            self.update_cell_count_display()
            self.update_target_cell_slider_only(ncells)
            
            # Restore running state if it was running before
            if was_running:
                self.sim.running = True
                self.run_button.setText("⏸ Pause")
                self.run_button.setProperty("active", True)
                self.run_button.style().unpolish(self.run_button)
                self.run_button.style().polish(self.run_button)
            
        except Exception as e:
            QMessageBox.critical(self, "Configuration Error", f"Failed to apply configuration:\n{str(e)}")

    def update_plot_after_config_change(self):
        """Update the plot after configuration changes"""
        positions = torch_to_numpy(self.sim.x)
        cell_types = self.sim.cell_types.cpu().numpy()
        colors = ['blue' if t == 0 else 'red' for t in cell_types]
        
        # Clear the current plot
        self.ax.clear()
        self.ax.set_facecolor('#f0f0f0')
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_xlim(0, self.sim.expanse)
        self.ax.set_ylim(0, self.sim.expanse)
        
        # Create new scatter plot and quiver
        self.scat = self.ax.scatter(*positions.T, s=400, alpha=0.5, c=colors)
        
        # Only create arrows if lambda1 > 0
        should_show_arrows = True
        if self.multi_type_mode:
            # Check same-type interactions only: type 0-type 0 and type 1-type 1
            type0_lambda1 = float(self.sim.lambda_matrix[0, 0, 1])
            type1_lambda1 = float(self.sim.lambda_matrix[1, 1, 1])
            should_show_arrows = type0_lambda1 > 0 or type1_lambda1 > 0
        else:
            should_show_arrows = (self.l1_val / self.l1_scale) > 0

        if should_show_arrows and len(positions) > 0:
            pol_dir = torch_to_numpy(self.sim.p)
            
            if self.multi_type_mode:
                # Filter arrows by cell type based on same-type lambda1 values
                cell_types = self.sim.cell_types.cpu().numpy()
                show_mask = np.zeros(len(positions), dtype=bool)
                
                # Type 0 cells: show arrows if type 0-type 0 has lambda1 > 0
                type0_lambda1 = float(self.sim.lambda_matrix[0, 0, 1])
                if type0_lambda1 > 0:
                    show_mask |= (cell_types == 0)
                
                # Type 1 cells: show arrows if type 1-type 1 has lambda1 > 0
                type1_lambda1 = float(self.sim.lambda_matrix[1, 1, 1])
                if type1_lambda1 > 0:
                    show_mask |= (cell_types == 1)
                
                if np.any(show_mask):
                    filtered_positions = positions[show_mask]
                    filtered_pol_dir = pol_dir[show_mask]
                    self.quiver = self.ax.quiver(*filtered_positions.T, *filtered_pol_dir.T,
                                                color='darkgreen', scale=8, width=0.003, alpha=0.7)
                else:
                    self.quiver = None
            else:
                self.quiver = self.ax.quiver(*positions.T, *pol_dir.T,
                                            color='darkgreen', scale=8, width=0.003, alpha=0.7)
        else:
            self.quiver = None
        
        self.canvas.draw_idle()

    def update_cell_count_display(self):
        """Update the live cell count display to reflect current number of cells"""
        current_ncells = self.sim.x.shape[0]
        
        if self.multi_type_mode and hasattr(self, 'current_cells_label'):
            # Show breakdown by cell type when in multi-type mode
            cell_types = self.sim.cell_types.cpu().numpy()
            type_0_count = np.sum(cell_types == 0)
            type_1_count = np.sum(cell_types == 1)
            self.current_cells_label.setText(f"Current Cells: {current_ncells} (🔵{type_0_count} | 🔴{type_1_count})")
        elif hasattr(self, 'current_cells_label'):
            # Show total count only in single-type mode
            self.current_cells_label.setText(f"Current Cells: {current_ncells}")
    
    def update_target_cell_slider_only(self, target_count):
        """Update only the target cell slider without affecting the live display"""
        if hasattr(self, 'ncells_slider') and hasattr(self, 'ncells_label'):
            # Block signals to prevent triggering the change callback
            self.ncells_slider.blockSignals(True)
            self.ncells_slider.setValue(target_count)
            self.ncells_label.setText(f"Target Cells: {target_count}")
            self.ncells_val = target_count
            self.ncells_slider.blockSignals(False)

    def toggle_multi_type(self):
        """Toggle multi-type mode on/off"""
        self.multi_type_mode = not self.multi_type_mode
        
        if self.multi_type_mode:
            # Enable multi-type mode
            self.multi_type_button.setText("Multi-Type: ON")
            self.multi_type_button.setProperty("active", True)
            self.type_selection_widget.setVisible(True)
            self.multi_lambda_widget.setVisible(True)
            self.multi_division_widget.setVisible(True)
            
            # Hide original lambda and division sliders and header
            for widget in self.original_lambda_widgets:
                widget.setVisible(False)
            for widget in self.original_division_widgets:
                widget.setVisible(False)
            self.lambda_header.setVisible(False)  # Hide the original lambda header
        else:
            # Disable multi-type mode
            self.multi_type_button.setText("Enable Multi-Type")
            self.multi_type_button.setProperty("active", False)
            self.type_selection_widget.setVisible(False)
            self.multi_lambda_widget.setVisible(False)
            self.multi_division_widget.setVisible(False)
            
            # Show original lambda and division sliders and header
            for widget in self.original_lambda_widgets:
                widget.setVisible(True)
            for widget in self.original_division_widgets:
                widget.setVisible(True)
            self.lambda_header.setVisible(True)  # Show the original lambda header
            
            # Convert all cells to type 0
            with torch.no_grad():
                self.sim.cell_types.fill_(0)
            
            # Update lambda matrix with current original slider values
            lambda0 = self.l0_val / self.l0_scale
            lambda1 = self.l1_val / self.l1_scale
            self.sim.update_lambda(0, 0, lambda0, lambda1)  # Type 0 - Type 0
            self.sim.update_lambda(0, 1, lambda0, lambda1)  # Type 0 - Type 1
            self.sim.update_lambda(1, 0, lambda0, lambda1)  # Type 1 - Type 0 (same as 0-1)
            self.sim.update_lambda(1, 1, lambda0, lambda1)  # Type 1 - Type 1
        
        # Refresh button style
        self.multi_type_button.style().unpolish(self.multi_type_button)
        self.multi_type_button.style().polish(self.multi_type_button)
        
        # Update cell count display to reflect the new mode
        self.update_cell_count_display()

    def select_spawn_type(self, cell_type):
        """Select which cell type to spawn when clicking"""
        self.selected_spawn_type = cell_type
        self.type0_button.setChecked(cell_type == 0)
        self.type1_button.setChecked(cell_type == 1)
        
        # Update button properties for styling
        if cell_type == 0:
            self.type0_button.setProperty("spawn_type", "0")
            self.type1_button.setProperty("spawn_type", "")
        else:
            self.type0_button.setProperty("spawn_type", "")
            self.type1_button.setProperty("spawn_type", "1")
        
        # Refresh button styles
        self.type0_button.style().unpolish(self.type0_button)
        self.type0_button.style().polish(self.type0_button)
        self.type1_button.style().unpolish(self.type1_button)
        self.type1_button.style().polish(self.type1_button)

    def on_lambda_changed(self, type_i, type_j, lambda_idx, value):
        """Handle lambda slider changes"""
        # Get current lambda values for this interaction
        current_lambda0 = float(self.sim.lambda_matrix[type_i, type_j, 0])
        current_lambda1 = float(self.sim.lambda_matrix[type_i, type_j, 1])
        
        # Update the changed lambda value
        if lambda_idx == 0:
            current_lambda0 = value
        else:
            current_lambda1 = value
        
        # Check if sum constraint is enabled for this interaction
        enforce_sum = self.sum_constraints.get((type_i, type_j), True)
        
        if enforce_sum:
            # Enforce lambda0 + lambda1 = 1.0 by adjusting the other slider
            if lambda_idx == 0:
                # λ0 was changed, adjust λ1 so they sum to 1.0
                current_lambda1 = 1.0 - current_lambda0
            else:
                # λ1 was changed, adjust λ0 so they sum to 1.0
                current_lambda0 = 1.0 - current_lambda1
            
            # Ensure values stay within [0, 1] bounds
            current_lambda0 = max(0.0, min(1.0, current_lambda0))
            current_lambda1 = max(0.0, min(1.0, current_lambda1))
            
            # Update the other slider to maintain sum = 1.0
            other_lambda_idx = 1 - lambda_idx
            other_slider = self.lambda_sliders[(type_i, type_j)][other_lambda_idx]
            other_label = self.lambda_labels[(type_i, type_j)][other_lambda_idx]
            other_value = current_lambda1 if other_lambda_idx == 1 else current_lambda0
            
            # Temporarily block signals to prevent recursive updates
            other_slider.blockSignals(True)
            other_slider.setValue(int(other_value * 100))
            other_label.setText(f"λ{other_lambda_idx}: {other_value:.2f}")
            other_slider.blockSignals(False)
        
        # Update simulation with new values
        self.sim.update_lambda(type_i, type_j, current_lambda0, current_lambda1)
        
        # If this is the Type 0 ↔ Type 1 interaction, also update Type 1 ↔ Type 0
        if (type_i, type_j) == (0, 1):
            self.sim.update_lambda(1, 0, current_lambda0, current_lambda1)
        
        # Update display to show/hide arrows based on new lambda1 values
        self.update_plot()

    def on_sum_constraint_changed(self, type_i, type_j, state):
        """Handle sum constraint checkbox changes for multi-type sliders"""
        constraint_enabled = state == Qt.CheckState.Checked.value
        self.sum_constraints[(type_i, type_j)] = constraint_enabled
        
        # If this is the Type 0 ↔ Type 1 interaction, also update Type 1 ↔ Type 0
        if (type_i, type_j) == (0, 1):
            self.sum_constraints[(1, 0)] = constraint_enabled

    def on_original_sum_constraint_changed(self, state):
        """Handle sum constraint checkbox change for original sliders"""
        self.original_sum_constraint = state == Qt.CheckState.Checked.value

    def toggle_run(self):
        self.sim.running = not self.sim.running
        
        if self.sim.running:
            self.run_button.setText("⏸ Pause")
            self.run_button.setProperty("active", True)
        else:
            self.run_button.setText("▶ Run")
            self.run_button.setProperty("active", False)
        
        # Refresh button style
        self.run_button.style().unpolish(self.run_button)
        self.run_button.style().polish(self.run_button)

    def toggle_recording(self):
        """Toggle recording mode on/off"""
        self.recording = not self.recording
        
        if self.recording:
            # Start recording
            self.record_button.setText("⏹ Stop Recording")
            self.record_button.setProperty("active", True)
            self.recorded_positions = []
            self.recorded_polarities = []
            self.recorded_cell_types = []
            self.export_button.setEnabled(False)
            self.export_mp4_button.setEnabled(False)
            self.recording_status.setText("Recording: ON - Model interaction disabled while recording (0 timesteps)")
            self.recording_status.setStyleSheet("""
                QLabel {
                    color: #e74c3c;
                    font-size: 10px;
                    font-weight: bold;
                    padding: 4px;
                    margin: 2px 0px;
                }
            """)
            # Record initial state
            self.recorded_positions.append(torch_to_numpy(self.sim.x).copy())
            self.recorded_polarities.append(torch_to_numpy(self.sim.p).copy())
            self.recorded_cell_types.append(torch_to_numpy(self.sim.cell_types).copy())
        else:
            # Stop recording
            self.record_button.setText("⏺ Start Recording")
            self.record_button.setProperty("active", False)
            self.recording_status.setText(f"Recording: OFF ({len(self.recorded_positions)} timesteps)")
            self.recording_status.setStyleSheet("""
                QLabel {
                    color: #7f8c8d;
                    font-size: 10px;
                    font-weight: bold;
                    padding: 4px;
                    margin: 2px 0px;
                }
            """)
            self.export_button.setEnabled(len(self.recorded_positions) > 0)
            self.export_mp4_button.setEnabled(len(self.recorded_positions) > 0)
        
        # Refresh button style
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)

    def export_recording(self):
        """Export recorded data to .npy file"""
        if not self.recorded_positions or not self.recorded_polarities or not self.recorded_cell_types:
            QMessageBox.warning(self, "No Data", "No recording data to export!")
            return
        
        # Check for variable cell numbers (which could cause issues)
        cell_counts = [pos.shape[0] for pos in self.recorded_positions]
        if len(set(cell_counts)) > 1:
            reply = QMessageBox.question(self, "Variable Cell Count", 
                f"Warning: Cell count varied during recording (min: {min(cell_counts)}, max: {max(cell_counts)}).\n"
                "This may cause issues when analyzing the data. Continue export?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.No:
                return
        
        # Open file dialog
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Recording", 
            f"recording_{len(self.recorded_positions)}_timesteps.npy",
            "NumPy files (*.npy)"
        )
        
        if file_path:
            try:
                # Create the tuple format requested: (cell_types, x_lst, p_lst)
                recording_data = (self.recorded_cell_types, self.recorded_positions, self.recorded_polarities)
                np.save(file_path, recording_data)
                QMessageBox.information(self, "Export Successful", 
                    f"Recording saved to {file_path}\n"
                    f"Timesteps: {len(self.recorded_positions)}\n"
                    f"Format: (cell_types, positions, polarities)\n"
                    f"Average cells per timestep: {sum(cell_counts)/len(cell_counts):.1f}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", f"Failed to save file:\n{str(e)}")

    def export_recording_mp4(self):
        """Export recorded data as MP4 video"""
        if not self.recorded_positions or not self.recorded_polarities or not self.recorded_cell_types:
            QMessageBox.warning(self, "No Data", "No recording data to export!")
            return
        
        # Show warning about export time and simulation unavailability
        warning_msg = QMessageBox(self)
        warning_msg.setWindowTitle("MP4 Export Warning")
        warning_msg.setIcon(QMessageBox.Icon.Warning)
        warning_msg.setText("MP4 Export Notice")
        warning_msg.setInformativeText(
            f"Creating an MP4 video with {len(self.recorded_positions)} frames may take several minutes.\n\n"
            "⚠️ The simulation will be UNAVAILABLE during export.\n"
            "⚠️ You will not be able to interact with the interface until export is complete.\n\n"
            "Do you want to proceed with the export?"
        )
        warning_msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        warning_msg.setDefaultButton(QMessageBox.StandardButton.No)
        
        if warning_msg.exec() != QMessageBox.StandardButton.Yes:
            return
        
        # Open file dialog
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Video", 
            f"recording_{len(self.recorded_positions)}_timesteps.mp4",
            "MP4 files (*.mp4)"
        )
        
        if not file_path:
            return
            
        try:
            # Disable the main interface during export
            self.setEnabled(False)
            
            # Show progress dialog
            progress_dialog = QMessageBox(None)  # Parent None so it shows even when main window disabled
            progress_dialog.setWindowTitle("Generating Video")
            progress_dialog.setText(f"Creating MP4 video with {len(self.recorded_positions)} frames...\n\nThis may take several minutes.\nPlease wait...")
            progress_dialog.setStandardButtons(QMessageBox.StandardButton.NoButton)
            progress_dialog.show()
            QApplication.processEvents()
            
            # Create figure for animation with GUI-like styling
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.set_xlim(0, self.sim.expanse)
            ax.set_ylim(0, self.sim.expanse)
            ax.set_aspect('equal')
            
            # Style the plot to match the GUI
            ax.set_xticks([])  # Remove x-axis ticks
            ax.set_yticks([])  # Remove y-axis ticks
            ax.set_facecolor('white')  # White background like GUI
            fig.patch.set_facecolor('white')  # White figure background
            
            # Initialize empty plots
            scat = ax.scatter([], [], s=400, alpha=0.7)
            quiver = ax.quiver([], [], [], [], color='darkgreen', scale=8, width=0.003, alpha=0.7)
            
            def animate(frame):
                # Clear previous frame
                ax.clear()
                ax.set_xlim(0, self.sim.expanse)
                ax.set_ylim(0, self.sim.expanse)
                ax.set_aspect('equal')
                
                # Apply GUI-like styling to each frame
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_facecolor('white')
                
                # # Optional: Add frame counter (can be removed if not desired)
                # ax.text(0.02, 0.98, f'Frame {frame}/{len(self.recorded_positions)-1}', 
                #        transform=ax.transAxes, fontsize=10, verticalalignment='top',
                #        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
                
                # Get data for this frame
                positions = self.recorded_positions[frame]
                polarities = self.recorded_polarities[frame]
                cell_types = self.recorded_cell_types[frame]
                
                if len(positions) == 0:
                    return []
                
                # Create colors based on cell types (same as GUI)
                colors = ['blue' if t == 0 else 'red' for t in cell_types]
                
                # Draw cells with GUI styling
                scat = ax.scatter(positions[:, 0], positions[:, 1], s=400, alpha=0.5, c=colors)
                
                # Draw arrows (check if we should show them based on lambda1 values)
                should_show_arrows = True
                if self.multi_type_mode:
                    type0_lambda1 = float(self.sim.lambda_matrix[0, 0, 1])
                    type1_lambda1 = float(self.sim.lambda_matrix[1, 1, 1])
                    should_show_arrows = type0_lambda1 > 0 or type1_lambda1 > 0
                else:
                    should_show_arrows = (self.l1_val / self.l1_scale) > 0
                
                if should_show_arrows and len(positions) > 0:
                    if self.multi_type_mode:
                        # Filter arrows by cell type
                        show_mask = np.zeros(len(positions), dtype=bool)
                        
                        type0_lambda1 = float(self.sim.lambda_matrix[0, 0, 1])
                        if type0_lambda1 > 0:
                            show_mask |= (cell_types == 0)
                        
                        type1_lambda1 = float(self.sim.lambda_matrix[1, 1, 1])
                        if type1_lambda1 > 0:
                            show_mask |= (cell_types == 1)
                        
                        if np.any(show_mask):
                            filtered_positions = positions[show_mask]
                            filtered_polarities = polarities[show_mask]
                            ax.quiver(filtered_positions[:, 0], filtered_positions[:, 1],
                                    filtered_polarities[:, 0]*0.3, filtered_polarities[:, 1]*0.3,
                                    color='darkgreen', scale=8, width=0.003, alpha=0.7)
                    else:
                        ax.quiver(positions[:, 0], positions[:, 1],
                                polarities[:, 0]*0.3, polarities[:, 1]*0.3,
                                color='darkgreen', scale=8, width=0.003, alpha=0.7)
                
                return [scat]
            
            # Create animation with 3x faster playback speed
            ani = animation.FuncAnimation(fig, animate, frames=len(self.recorded_positions), 
                                        interval=33, blit=False, repeat=False)  # ~33ms = 30 FPS, 3x faster than before
            
            # Try different writers in order of preference
            writers_to_try = ['ffmpeg', 'pillow']
            writer_used = None
            
            for writer_name in writers_to_try:
                try:
                    if writer_name == 'ffmpeg':
                        Writer = animation.writers['ffmpeg']
                        writer = Writer(fps=30, metadata=dict(artist='Cell Simulation'), bitrate=1800)  # Increased FPS to 30 for smoother playback
                        ani.save(file_path, writer=writer)
                        writer_used = 'ffmpeg'
                        break
                    elif writer_name == 'pillow':
                        # Fallback: save as GIF instead if ffmpeg fails
                        gif_path = file_path.replace('.mp4', '.gif')
                        Writer = animation.writers['pillow']
                        writer = Writer(fps=30, metadata=dict(artist='Cell Simulation'))  # Increased FPS for GIF too
                        ani.save(gif_path, writer=writer)
                        writer_used = 'pillow'
                        file_path = gif_path  # Update file_path for success message
                        break
                except Exception as e:
                    continue
            
            if writer_used is None:
                raise RuntimeError("No suitable video writer found. Please install ffmpeg or ensure pillow is available.")
            
            # Close the figure
            plt.close(fig)
            
            # Close progress dialog and re-enable interface
            progress_dialog.close()
            self.setEnabled(True)
            
            # Show success message
            format_used = "MP4" if writer_used == 'ffmpeg' else "GIF"
            QMessageBox.information(self, "Export Successful", 
                f"{format_used} saved to {file_path}\n"
                f"Frames: {len(self.recorded_positions)}\n"
                f"Duration: ~{len(self.recorded_positions)/30:.1f} seconds at 30 FPS (3x speed)\n"
                f"Writer used: {writer_used}")
            
        except ImportError as e:
            progress_dialog.close()
            self.setEnabled(True)
            QMessageBox.critical(self, "Export Error", 
                f"Required libraries not available: {str(e)}\n\n"
                "To fix this issue:\n"
                "1. Install ffmpeg: conda install ffmpeg\n"
                "2. Or install pillow: conda install pillow\n"
                "3. Restart the application")
        except Exception as e:
            progress_dialog.close()
            self.setEnabled(True)
            QMessageBox.critical(self, "Export Error", f"Failed to create video:\n{str(e)}\n\n"
                "Possible solutions:\n"
                "1. Ensure ffmpeg is properly installed: conda install ffmpeg\n"
                "2. Try restarting the application\n"
                "3. Check that the output directory is writable")

    def update_plot(self):
        self.sim.step()
        
        # Update cell count slider to reflect current number of cells
        self.update_cell_count_display()
        
        # Record data if recording is active and simulation is running
        if self.recording and self.sim.running:
            self.recorded_positions.append(torch_to_numpy(self.sim.x).copy())
            self.recorded_polarities.append(torch_to_numpy(self.sim.p).copy())
            self.recorded_cell_types.append(torch_to_numpy(self.sim.cell_types).copy())
            # Update recording status
            self.recording_status.setText(f"Recording: ON ({len(self.recorded_positions)} timesteps)")
            self.recording_status.setStyleSheet("""
                QLabel {
                    color: #e74c3c;
                    font-size: 10px;
                    font-weight: bold;
                    padding: 4px;
                    margin: 2px 0px;
                }
            """)
        
        positions = torch_to_numpy(self.sim.x)
        cell_types = self.sim.cell_types.cpu().numpy()
        colors = ['blue' if t == 0 else 'red' for t in cell_types]
        
        # Update scatter plot with colors based on cell type
        self.scat.set_offsets(positions)
        self.scat.set_color(colors)
        
        # Update polarization arrows
        pol_dir = torch_to_numpy(self.sim.p)  # shape (N,2)

        # Remove old quiver if it exists
        if hasattr(self, 'quiver') and self.quiver is not None:
            try:
                self.quiver.remove()
            except (ValueError, AttributeError):
                pass  # Quiver was already removed or doesn't exist
            self.quiver = None

        # Check if we should show arrows based on lambda1 values
        should_show_arrows = True
        if self.multi_type_mode:
            # In multi-type mode, show arrows based on same-type interactions only
            # Type 0 arrows shown if lambda1 > 0 for type 0-type 0 interaction
            # Type 1 arrows shown if lambda1 > 0 for type 1-type 1 interaction
            type0_lambda1 = float(self.sim.lambda_matrix[0, 0, 1])  # Type 0 - Type 0
            type1_lambda1 = float(self.sim.lambda_matrix[1, 1, 1])  # Type 1 - Type 1
            should_show_arrows = type0_lambda1 > 0 or type1_lambda1 > 0
        else:
            # In single-type mode, check the single lambda1 value
            should_show_arrows = (self.l1_val / self.l1_scale) > 0

        # Only create quiver if we should show arrows
        if should_show_arrows and len(positions) > 0:
            # Check if we need to filter arrows by cell type (more granular control)
            if self.multi_type_mode:
                # Get cell types
                cell_types = self.sim.cell_types.cpu().numpy()
                
                # Create masks for each cell type based on their same-type lambda1
                show_mask = np.zeros(len(positions), dtype=bool)
                
                # Type 0 cells: show arrows if type 0-type 0 has lambda1 > 0
                type0_lambda1 = float(self.sim.lambda_matrix[0, 0, 1])
                if type0_lambda1 > 0:
                    show_mask |= (cell_types == 0)
                
                # Type 1 cells: show arrows if type 1-type 1 has lambda1 > 0
                type1_lambda1 = float(self.sim.lambda_matrix[1, 1, 1])
                if type1_lambda1 > 0:
                    show_mask |= (cell_types == 1)
                
                # Filter positions and directions to only show arrows where appropriate
                if np.any(show_mask):
                    filtered_positions = positions[show_mask]
                    filtered_pol_dir = pol_dir[show_mask]
                    
                    self.quiver = self.ax.quiver(
                        filtered_positions[:,0], filtered_positions[:,1],
                        filtered_pol_dir[:,0]*0.3, filtered_pol_dir[:,1]*0.3,
                        color='darkgreen', scale=8, width=0.003, alpha=0.7
                    )
                else:
                    self.quiver = None
            else:
                # Single-type mode: show all arrows
                self.quiver = self.ax.quiver(
                    positions[:,0], positions[:,1],
                    pol_dir[:,0]*0.3, pol_dir[:,1]*0.3,
                    color='darkgreen', scale=8, width=0.003, alpha=0.7
                )
        else:
            # No arrows should be shown
            self.quiver = None

        self.canvas.draw_idle()

    def on_eta_slider_changed(self, value):
        self.sim.update_eta(value / self.eta_scale)  # Scale down to match the expected range

    def on_division_slider_changed(self, value):
        """Handle single-type division slider (applies to all cells when multi-type is disabled)"""
        division_prob = value / 200000.0  # Scale from 0-1000 to 0-0.005
        self.division_val = value
        
        # Update both types with the same value when in single-type mode
        self.sim.update_division_prob(0, division_prob)
        self.sim.update_division_prob(1, division_prob)

    def on_type_division_changed(self, cell_type, value):
        """Handle type-specific division sliders"""
        division_prob = value / 200000.0  # Scale from 0-1000 to 0-0.005
        
        if cell_type == 0:
            self.division0_val = value
        else:
            self.division1_val = value
        
        self.sim.update_division_prob(cell_type, division_prob)

    def on_l0_slider_changed(self, value):
        """Handle original λ₀ slider (only used when multi-type is disabled)"""
        self.l0_val = value
        
        if self.original_sum_constraint:
            # Enforce sum = 100 (which becomes 1.0 when scaled)
            self.l1_val = 100 - self.l0_val
            # Block signals to prevent recursive updates
            self.l1_slider.blockSignals(True)
            self.l1_slider.setValue(self.l1_val)
            self.l1_slider.blockSignals(False)
        
        # Update all interaction types with the same values
        lambda0 = self.l0_val / self.l0_scale
        lambda1 = self.l1_val / self.l1_scale
        self.sim.update_lambda(0, 0, lambda0, lambda1)  # Type 0 - Type 0
        self.sim.update_lambda(0, 1, lambda0, lambda1)  # Type 0 - Type 1
        self.sim.update_lambda(1, 0, lambda0, lambda1)  # Type 1 - Type 0 (same as 0-1)
        self.sim.update_lambda(1, 1, lambda0, lambda1)  # Type 1 - Type 1
        self.l0_label.setText(f"λ₀: {lambda0:.2f}")
        self.l1_label.setText(f"λ₁: {lambda1:.2f}")  # Update both labels
        
        # Update display to show/hide arrows based on new lambda1 value
        self.update_plot()

    def on_l1_slider_changed(self, value):
        """Handle original λ₁ slider (only used when multi-type is disabled)"""
        self.l1_val = value
        
        if self.original_sum_constraint:
            # Enforce sum = 100 (which becomes 1.0 when scaled)
            self.l0_val = 100 - self.l1_val
            # Block signals to prevent recursive updates
            self.l0_slider.blockSignals(True)
            self.l0_slider.setValue(self.l0_val)
            self.l0_slider.blockSignals(False)
        
        # Update all interaction types with the same values
        lambda0 = self.l0_val / self.l0_scale
        lambda1 = self.l1_val / self.l1_scale
        self.sim.update_lambda(0, 0, lambda0, lambda1)  # Type 0 - Type 0
        self.sim.update_lambda(0, 1, lambda0, lambda1)  # Type 0 - Type 1
        self.sim.update_lambda(1, 0, lambda0, lambda1)  # Type 1 - Type 0 (same as 0-1)
        self.sim.update_lambda(1, 1, lambda0, lambda1)  # Type 1 - Type 1
        self.l1_label.setText(f"λ₁: {lambda1:.2f}")
        self.l0_label.setText(f"λ₀: {lambda0:.2f}")  # Update both labels
        
        # Update display to show/hide arrows based on new lambda1 value
        self.update_plot()

    def on_click(self, event):
        # Disable interaction while recording
        if self.recording:
            return
            
        if event.inaxes != self.ax:
            return
        click_pos = np.array([event.xdata, event.ydata])
        distances = np.linalg.norm(torch_to_numpy(self.sim.x) - click_pos, axis=1)
        if event.button == 1:  # Left click
            if distances.min() < 0.5:
                self.selected_cell = distances.argmin()
            else:
                # Add cell of the selected spawn type (only if multi-type is enabled)
                spawn_type = self.selected_spawn_type if self.multi_type_mode else 0
                self.sim.add_cell(click_pos, spawn_type)
                self.update_cell_count_display()
        elif event.button == 3:  # Right click
            if distances.min() < 0.5:
                self.sim.remove_cell(distances.argmin())
                self.update_cell_count_display()

    def on_motion(self, event):
        # Disable interaction while recording
        if self.recording:
            return
            
        if self.selected_cell is not None and event.inaxes == self.ax:
            self.sim.move_cell(self.selected_cell, [event.xdata, event.ydata])

    def on_release(self, event):
        # Disable interaction while recording
        if self.recording:
            return
            
        self.selected_cell = None

    def on_scroll(self, event):
        """Handle mouse wheel scrolling to change polarity of grabbed cells"""
        # Disable interaction while recording
        if self.recording:
            return
            
        if self.selected_cell is not None:
            # Rotation angle based on scroll direction
            angle_step = np.pi / 9  # 20 degrees in radians
            angle = angle_step if event.step > 0 else -angle_step
            
            # Create rotation matrix
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation_matrix = torch.tensor([[cos_a, -sin_a], [sin_a, cos_a]], 
                                         device=device, dtype=torch.float32)
            
            with torch.no_grad():
                # Rotate the polarity vector of the selected cell
                current_p = self.sim.p[self.selected_cell]
                new_p = torch.matmul(rotation_matrix, current_p)
                
                # Update the polarity (it should already be normalized, but ensure it is)
                new_p = new_p / torch.linalg.norm(new_p)
                self.sim.p[self.selected_cell] = new_p

# -------------------------------------------------
# Run the app
# -------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Show welcome dialog first
    welcome = WelcomeDialog()
    if welcome.exec() == QDialog.DialogCode.Accepted:
        # User clicked "Start Simulation"
        window = SimulationWindow()
        window.show()
        sys.exit(app.exec())
    else:
        # User closed the dialog
        sys.exit(0)
import carla
import random
import time

def draw_spawn_points_index(world):
    """Mark the index number of all spawn points on the map"""
    spawn_points = world.get_map().get_spawn_points()
    debug = world.debug
    
    for idx, spawn_point in enumerate(spawn_points):
        # Draw green text label 5 meters above the spawn point position
        location = spawn_point.location + carla.Location(z=0.0)
        debug.draw_string(
            location,
            str(idx),
            color=carla.Color(0, 255, 0),  # Green
            life_time=10000.0,  # Last for 100 seconds
            persistent_lines=True
        )
        
        # Optional: Draw arrow to indicate direction (red)
        forward_vec = spawn_point.get_forward_vector()
        end_location = location + forward_vec * 2.0  # Arrow length 2 meters
        debug.draw_arrow(
            location,
            end_location,
            thickness=0.25,
            arrow_size=0.5,
            color=carla.Color(255, 0, 0),
            life_time=10000.0
        )
  
    return spawn_points

# Main program
try:
    # Connect to CARLA server and load map
    client = carla.Client('localhost', 2000)
    client.set_timeout(1000.0)
    world = client.load_world('Town01_Opt')

    # Mark all spawn points
    spawn_points = draw_spawn_points_index(world)

    # Get spectator object
    spectator = world.get_spectator()
    
    print("Spawn point indexes have been marked on the map! Press Ctrl+C to exit.")
    

except KeyboardInterrupt:
    print("\nProgram terminated")
import carla
import random
import time
import math

def draw_nearby_spawn_points(world, center_location, max_distance=800):
    """Mark spawn point index numbers within specified distance around initial view on map, avoid duplicate marking for coincident points"""
    spawn_points = world.get_map().get_spawn_points()
    debug = world.debug
    
    # Record marked positions to avoid duplicates
    marked_locations = set()
    
    for idx, spawn_point in enumerate(spawn_points):
        # Calculate distance between spawn point and center position
        dx = spawn_point.location.x - center_location.x
        dy = spawn_point.location.y - center_location.y
        distance = math.sqrt(dx**2 + dy**2)  # Calculate planar distance
        
        # Only process spawn points within specified distance
        if distance <= max_distance:
            # Create position key (rounded to 1 decimal place to ignore tiny coordinate differences)
            location_key = (
                round(spawn_point.location.x, 1),
                round(spawn_point.location.y, 1),
                round(spawn_point.location.z, 1)
            )
            
            # Skip if this position has already been marked
            if location_key in marked_locations:
                continue
                
            # Mark this position as processed
            marked_locations.add(location_key)
            
            # Draw red text label above spawn point
            location = spawn_point.location + carla.Location(z=0.0)
            debug.draw_string(
                location,
                str(idx),
                color=carla.Color(255, 0, 0),  # Red color
                life_time=10000.0,  # Persist for 10000 seconds
                persistent_lines=True
            )
            
            # Draw red arrow to indicate spawn orientation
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

def get_spectator_info(spectator):
    """Get and format spectator camera coordinates and rotation data"""
    transform = spectator.get_transform()
    location = transform.location
    rotation = transform.rotation
    
    return (f"Current Position: X={location.x:.2f}, Y={location.y:.2f}, Z={location.z:.2f} | "
            f"Rotation: Pitch={rotation.pitch:.2f}, Yaw={rotation.yaw:.2f}, Roll={rotation.roll:.2f}")

# Main program
try:
    # Connect to CARLA server and load map
    client = carla.Client('localhost', 2000)
    client.set_timeout(10000.0)
    world = client.load_world('Town13')

   
    # Set initial spectator view
    spectator = world.get_spectator()
    initial_transform = carla.Transform(
        carla.Location(x=-3707.86, y= 4565.53, z=204),
        carla.Rotation(pitch=-90, yaw=0, roll=0)  # pitch=-90 means top-down overhead view
    )
    spectator.set_transform(initial_transform)
    
    # Use initial spectator position as center, only mark spawn points within 3000 meters radius
    center_location = initial_transform.location
    spawn_points = draw_nearby_spawn_points(world, center_location, max_distance=3000)
    '''
    first_spawn_point_idx = 8700
    spectator = world.get_spectator()
    first_spawn_transform = spawn_points[first_spawn_point_idx]
            
    # Adjust camera height and angle (lift slightly and tilt backward)
    new_location = first_spawn_transform.location + carla.Location(z=10, x=-5)
    new_rotation = carla.Rotation(
        pitch=-15,  # Slight downward viewing angle
        yaw=first_spawn_transform.rotation.yaw,
        roll=0
    )
    spectator_transform = carla.Transform(new_location, new_rotation)
    spectator.set_transform(spectator_transform)
    '''
    print("Spawn point indexes within 400 meters of initial view have been marked! Initial camera view set.")
    print("You can freely move the spectator camera, press Ctrl+C to exit.")
    print("-" * 80)
    
    # Store previous position to detect view changes
    last_location = None
    last_rotation = None
    
    # Keep program running until user interrupt
    while True:
        # Fetch current spectator camera data
        current_info = get_spectator_info(spectator)
        current_transform = spectator.get_transform()
        current_location = current_transform.location
        current_rotation = current_transform.rotation
        
        # Only print data when position or rotation changes to avoid redundant output
        if (last_location is None or 
            last_rotation is None or
            abs(current_location.x - last_location.x) > 0.1 or
            abs(current_location.y - last_location.y) > 0.1 or
            abs(current_location.z - last_location.z) > 0.1 or
            abs(current_rotation.pitch - last_rotation.pitch) > 0.1 or
            abs(current_rotation.yaw - last_rotation.yaw) > 0.1 or
            abs(current_rotation.roll - last_rotation.roll) > 0.1):
            
            print(current_info)
            last_location = current_location
            last_rotation = current_rotation
        
        time.sleep(0.1)  # Check camera state every 0.1s to reduce CPU usage

except KeyboardInterrupt:
    print("\nProgram terminated")
except Exception as e:
    print(f"Error occurred: {e}")
import carla
import sys
import time
import os
import cv2
import numpy as np
from datetime import datetime
import math
import queue
import open3d as o3d
import json
import random

# Set CARLA PythonAPI path
carla_root = 'your/path/to/CARLA_Latest/PythonAPI/carla'
sys.path.append(carla_root)

from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.controller import VehiclePIDController
from agents.tools.misc import distance_vehicle

# Create main output directory
output_dir = ""
os.makedirs(output_dir, exist_ok=True)

# Define weather configurations
WEATHER_CONFIGS = {
    "clear": carla.WeatherParameters.ClearNoon,
    #"evening": carla.WeatherParameters(cloudiness=5.000000, precipitation=0.000000, precipitation_deposits=0.000000, wind_intensity=10.000000, sun_azimuth_angle=-1.000000, sun_altitude_angle=1.000000, fog_density=2.000000, fog_distance=0.750000, fog_falloff=0.100000, wetness=0.000000, scattering_intensity=1.000000, mie_scattering_scale=0.030000, rayleigh_scattering_scale=0.033100, dust_storm=0.000000),
}

class VideoRecorder:
    def __init__(self, width=720, height=480, fps=10):
        self.width = width
        self.height = height
        self.fps = fps
        self.writer = None
        self.frame_count = 0
        
    def start_recording(self, filename, output_dir):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"{filename}_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))
        print(f"Start recording MP4 video: {output_path}")
        return output_path
        
    def write_frame(self, image_array):
        """Receive processed numpy array"""
        if self.writer is not None:
            # Ensure correct color space (RGB to BGR)
            bgr_image = cv2.cvtColor(image_array[:, :, :3], cv2.COLOR_RGB2BGR)
            bgr_image = bgr_image[:, :, [2, 1, 0]]
            self.writer.write(bgr_image)
            self.frame_count += 1

    def stop_recording(self):
        if self.writer is not None:
            self.writer.release()
            print(f"Recording finished, total {self.frame_count} frames saved")
            self.writer = None
            self.frame_count = 0

def setup_carla(map_name=None, weather=None):
    client = carla.Client("localhost", 2000)
    client.set_timeout(10000.0)
    world = client.get_world()
    
    if map_name and world.get_map().name != map_name:
        print(f"Loading map: {map_name}")
        world = client.load_world(map_name)

    spectator = world.get_spectator()
    initial_transform = carla.Transform(
        carla.Location(x=3049, y=3465, z=210),
        carla.Rotation(pitch=-90, yaw=0, roll=0)  # pitch=-90 means top-down view
    )
    spectator.set_transform(initial_transform)
    
    # Set weather
    if weather is not None:
        world.set_weather(weather)
        print(f"Weather set to: {weather}")
    
    time.sleep(3)

    return client, world


def setup_synchronous_mode(world, fps=20):
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / fps
    world.apply_settings(settings)
    return settings

def setup_controllers(vehicle1, vehicle2):
    args_lateral_dict = {'K_P': 1.95, 'K_D': 0.2, 'K_I': 0.07, 'dt': 1.0 / 20.0}
    args_long_dict = {'K_P': 1, 'K_D': 0.0, 'K_I': 0.75, 'dt': 1.0 / 20.0}
    
    controller1 = VehiclePIDController(vehicle1, args_lateral_dict, args_long_dict)
    controller2 = VehiclePIDController(vehicle2, args_lateral_dict, args_long_dict)
    
    return controller1, controller2

def calculate_turn_angle(current_transform, next_waypoint):
    yaw = math.radians(current_transform.rotation.yaw)
    forward_vector = carla.Vector3D(x=math.cos(yaw), y=math.sin(yaw))
    current_location = current_transform.location
    waypoint_location = next_waypoint.transform.location
    direction_vector = carla.Vector3D(
        x=waypoint_location.x - current_location.x,
        y=waypoint_location.y - current_location.y
    )
    forward_vector = forward_vector.make_unit_vector()
    direction_vector = direction_vector.make_unit_vector()
    dot_product = forward_vector.x * direction_vector.x + forward_vector.y * direction_vector.y
    angle_rad = math.acos(max(-1.0, min(1.0, dot_product)))
    return math.degrees(angle_rad)

def save_camera_calibration(camera, vehicle_id, frame_id, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict):
    """Save camera intrinsic and extrinsic parameters to list"""
    calibration_data = {
        "vehicle_id": vehicle_id,
        "frame_id": frame_id,
        "base_idx": base_idx,
        "layer_num": layer_num,
        "offset_idx": offset_idx,
        "weather_type": weather_type,
        "intrinsic": {
            "width": camera.attributes["image_size_x"],
            "height": camera.attributes["image_size_y"],
            "fov": camera.attributes["fov"],
            # Calculate intrinsic matrix
            "fx": float(camera.attributes["image_size_x"]) / (2 * math.tan(math.radians(float(camera.attributes["fov"])) / 2)),
            "fy": float(camera.attributes["image_size_y"]) / (2 * math.tan(math.radians(float(camera.attributes["fov"])) / 2)),
            "cx": float(camera.attributes["image_size_x"]) / 2,
            "cy": float(camera.attributes["image_size_y"]) / 2
        },
        "extrinsic": {
            "location": {
                "x": camera.get_transform().location.x,
                "y": camera.get_transform().location.y,
                "z": camera.get_transform().location.z
            },
            "rotation": {
                "roll": camera.get_transform().rotation.roll,
                "pitch": camera.get_transform().rotation.pitch,
                "yaw": camera.get_transform().rotation.yaw
            }
        },
        "vehicle_transform": {
            "location": {
                "x": camera.parent.get_transform().location.x,
                "y": camera.parent.get_transform().location.y,
                "z": camera.parent.get_transform().location.z
            },
            "rotation": {
                "roll": camera.parent.get_transform().rotation.roll,
                "pitch": camera.parent.get_transform().rotation.pitch,
                "yaw": camera.parent.get_transform().rotation.yaw
            }
        },
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Append data to corresponding dict key by vehicle ID
    vehicle_key = f"vehicle{vehicle_id}"
    if vehicle_key not in calibration_data_dict:
        calibration_data_dict[vehicle_key] = []
    
    calibration_data_dict[vehicle_key].append(calibration_data)
    
    return calibration_data



def run_simulation(world, vehicle1, vehicle1_start_tf, vehicle2, vehicle2_start_tf, controller1, controller2, 
                  vehicle1_waypoints, vehicle2_waypoints, 
                  vehicle1_speed, vehicle2_speed, 
                  base_idx, layer_num, offset_idx, client, session_dir, town_name, weather_type):
    
    # Create subdirectories for current session
    videos_dir = os.path.join(session_dir, "videos")
    calibration_dir = os.path.join(session_dir, "calibration")
    
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(calibration_dir, exist_ok=True)
    
    calibration_data_dict = {}
    # Initialize waypoint tracking
    next_waypoint1 = vehicle1_waypoints[1][0]
    index1 = 1
    next_waypoint2 = vehicle2_waypoints[1][0]
    index2 = 1
    
    # Set synchronous mode
    settings = setup_synchronous_mode(world)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)

    # Sensor configuration
    frame_size = (720, 480)
    blueprint_lib = world.get_blueprint_library()
    
    # RGB camera configuration
    camera_bp = blueprint_lib.find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', str(frame_size[0]))
    camera_bp.set_attribute('image_size_y', str(frame_size[1]))
    camera_bp.set_attribute('fov', '110')
    
    # Create data queues - 4 direction camera queues for each vehicle
    # Vehicle 1
    image_queue1_front = queue.Queue()  # Vehicle1 front camera
    image_queue1_rear = queue.Queue()   # Vehicle1 rear camera
    image_queue1_left = queue.Queue()   # Vehicle1 left camera
    image_queue1_right = queue.Queue()  # Vehicle1 right camera
    
    # Vehicle 2
    image_queue2_front = queue.Queue()  # Vehicle2 front camera
    image_queue2_rear = queue.Queue()   # Vehicle2 rear camera
    image_queue2_left = queue.Queue()   # Vehicle2 left camera
    image_queue2_right = queue.Queue()  # Vehicle2 right camera
    
    # Spawn sensors - mount four-direction cameras for each vehicle
    # Vehicle1 front camera
    camera1_front = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=1, z=1.8)),  # Front mount position
        attach_to=vehicle1)
    camera1_front.listen(image_queue1_front.put)
    
    # Vehicle1 rear camera
    camera1_rear = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=-1, z=1.8), carla.Rotation(yaw=180)),  # Rear mount position, facing backward
        attach_to=vehicle1)
    camera1_rear.listen(image_queue1_rear.put)
    
    # Vehicle1 left camera
    camera1_left = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=0, y=-1, z=1.8), carla.Rotation(yaw=-90)),  # Left mount position, facing left
        attach_to=vehicle1)
    camera1_left.listen(image_queue1_left.put)
    
    # Vehicle1 right camera
    camera1_right = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=0, y=1, z=1.8), carla.Rotation(yaw=90)),  # Right mount position, facing right
        attach_to=vehicle1)
    camera1_right.listen(image_queue1_right.put)
    
    # Vehicle2 front camera
    camera2_front = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=1, z=1.8)),  # Front mount position
        attach_to=vehicle2)
    camera2_front.listen(image_queue2_front.put)
    
    # Vehicle2 rear camera
    camera2_rear = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=-1, z=1.8), carla.Rotation(yaw=180)),  # Rear mount position, facing backward
        attach_to=vehicle2)
    camera2_rear.listen(image_queue2_rear.put)
    
    # Vehicle2 left camera
    camera2_left = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=0, y=-1, z=1.8), carla.Rotation(yaw=-90)),  # Left mount position, facing left
        attach_to=vehicle2)
    camera2_left.listen(image_queue2_left.put)
    
    # Vehicle2 right camera
    camera2_right = world.spawn_actor(
        camera_bp,
        carla.Transform(carla.Location(x=0, y=1, z=1.8), carla.Rotation(yaw=90)),  # Right mount position, facing right
        attach_to=vehicle2)
    camera2_right.listen(image_queue2_right.put)
    
    # Video recorders - create recorder for four cameras per vehicle
    # Vehicle1
    recorder1_front = VideoRecorder(frame_size[0], frame_size[1])
    recording_name1_front = f"{town_name}_{weather_type}_vehicle1_front_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder1_front.start_recording(recording_name1_front, videos_dir)
    
    recorder1_rear = VideoRecorder(frame_size[0], frame_size[1])
    recording_name1_rear = f"{town_name}_{weather_type}_vehicle1_rear_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder1_rear.start_recording(recording_name1_rear, videos_dir)
    
    recorder1_left = VideoRecorder(frame_size[0], frame_size[1])
    recording_name1_left = f"{town_name}_{weather_type}_vehicle1_left_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder1_left.start_recording(recording_name1_left, videos_dir)
    
    recorder1_right = VideoRecorder(frame_size[0], frame_size[1])
    recording_name1_right = f"{town_name}_{weather_type}_vehicle1_right_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder1_right.start_recording(recording_name1_right, videos_dir)
    
    # Vehicle2
    recorder2_front = VideoRecorder(frame_size[0], frame_size[1])
    recording_name2_front = f"{town_name}_{weather_type}_vehicle2_front_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder2_front.start_recording(recording_name2_front, videos_dir)
    
    recorder2_rear = VideoRecorder(frame_size[0], frame_size[1])
    recording_name2_rear = f"{town_name}_{weather_type}_vehicle2_rear_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder2_rear.start_recording(recording_name2_rear, videos_dir)
    
    recorder2_left = VideoRecorder(frame_size[0], frame_size[1])
    recording_name2_left = f"{town_name}_{weather_type}_vehicle2_left_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder2_left.start_recording(recording_name2_left, videos_dir)
    
    recorder2_right = VideoRecorder(frame_size[0], frame_size[1])
    recording_name2_right = f"{town_name}_{weather_type}_vehicle2_right_base{base_idx}_layer{layer_num}_offset{offset_idx}"
    recorder2_right.start_recording(recording_name2_right, videos_dir)
    
    print(f"Start synchronized RGB image and depth data collection for 2 vehicles with 4 cameras each...")

    try:
        frame_count = 0
        if offset_idx == 1:
            max_frames = 40  # Max collect frame count
        else:
            max_frames = 500
        vehicle1_arrived = False
        vehicle2_arrived = False
        save_frame_count = 0

        while frame_count < max_frames:
            current_frame = world.tick()
            frame_count += 1
            
            # Get synchronized sensor data
            def get_sync_data(data_queue, current_frame):
                data = data_queue.get()
                while data.frame != current_frame:
                    data = data_queue.get()
                return data
            
            # Fetch all camera data
            # Vehicle1
            image1_front = get_sync_data(image_queue1_front, current_frame)
            image1_rear = get_sync_data(image_queue1_rear, current_frame)
            image1_left = get_sync_data(image_queue1_left, current_frame)
            image1_right = get_sync_data(image_queue1_right, current_frame)
            
            # Vehicle2
            image2_front = get_sync_data(image_queue2_front, current_frame)
            image2_rear = get_sync_data(image_queue2_rear, current_frame)
            image2_left = get_sync_data(image_queue2_left, current_frame)
            image2_right = get_sync_data(image_queue2_right, current_frame)
            
            if frame_count >= 18:
                # Save camera calibration data - save all 8 cameras' parameters
                # Vehicle1
                save_camera_calibration(camera1_front, 1, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                save_camera_calibration(camera1_rear, 1, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                save_camera_calibration(camera1_left, 1, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                save_camera_calibration(camera1_right, 1, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                
                # Vehicle2
                save_camera_calibration(camera2_front, 2, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                save_camera_calibration(camera2_rear, 2, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                save_camera_calibration(camera2_left, 2, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                save_camera_calibration(camera2_right, 2, save_frame_count, base_idx, layer_num, offset_idx, calibration_dir, weather_type, calibration_data_dict)
                
                # Process RGB image
                def process_image(image):
                    array = np.frombuffer(image.raw_data, dtype=np.uint8)
                    array = np.reshape(array, (image.height, image.width, 4))
                    return array[:, :, :3]  # Remove alpha channel
                
                # Process images from all cameras
                # Vehicle1
                img1_front = process_image(image1_front)
                img1_rear = process_image(image1_rear)
                img1_left = process_image(image1_left)
                img1_right = process_image(image1_right)
                
                # Vehicle2
                img2_front = process_image(image2_front)
                img2_rear = process_image(image2_rear)
                img2_left = process_image(image2_left)
                img2_right = process_image(image2_right)
                
                # Write frames to video file
                # Vehicle1
                recorder1_front.write_frame(img1_front)
                recorder1_rear.write_frame(img1_rear)
                recorder1_left.write_frame(img1_left)
                recorder1_right.write_frame(img1_right)
                
                # Vehicle2
                recorder2_front.write_frame(img2_front)
                recorder2_rear.write_frame(img2_rear)
                recorder2_left.write_frame(img2_left)
                recorder2_right.write_frame(img2_right)

                save_frame_count += 1

            # Update vehicle control logic
            if not vehicle1_arrived:
                vehicle1_transform = vehicle1.get_transform()
                lookahead_index = min(index1 + 8, len(vehicle1_waypoints) - 1)
                lookahead_waypoint = vehicle1_waypoints[lookahead_index][0]
                lookahead_turn_angle = calculate_turn_angle(vehicle1_transform, lookahead_waypoint)
                
                if lookahead_turn_angle > 20:
                    adjusted_speed1 = 20
                else:
                    adjusted_speed1 = vehicle1_speed

                control1 = controller1.run_step(adjusted_speed1, next_waypoint1)
                vehicle1.apply_control(control1)
                
                if distance_vehicle(next_waypoint1, vehicle1_transform) < 1.5:
                    index1 += 1
                    if index1 < len(vehicle1_waypoints):
                        next_waypoint1 = vehicle1_waypoints[index1][0]
                    else:
                        vehicle1_arrived = True
                        vehicle1.apply_control(carla.VehicleControl(brake=1.0))
                        print("Vehicle 1 reached destination")
            
            if not vehicle2_arrived:
                vehicle2_transform = vehicle2.get_transform()
                lookahead_index = min(index2 + 8, len(vehicle2_waypoints) - 1)
                lookahead_waypoint = vehicle2_waypoints[lookahead_index][0]
                lookahead_turn_angle = calculate_turn_angle(vehicle2_transform, lookahead_waypoint)
      
                if lookahead_turn_angle > 20:
                    adjusted_speed2 = 20
                else:
                    adjusted_speed2 = vehicle2_speed
                
                
                control2 = controller2.run_step(adjusted_speed2, next_waypoint2)
                vehicle2.apply_control(control2)
                
                if distance_vehicle(next_waypoint2, vehicle2_transform) < 1.5:
                    index2 += 1
                    if index2 < len(vehicle2_waypoints):
                        next_waypoint2 = vehicle2_waypoints[index2][0]
                    else:
                        vehicle2_arrived = True
                        vehicle2.apply_control(carla.VehicleControl(brake=1.0))
                        print("Vehicle 2 reached destination")
            
            # Check if both vehicles finished route
            if vehicle1_arrived and vehicle2_arrived:
                print("Both vehicles arrived at destinations")
                break
      
            if cv2.waitKey(1) == ord('q'):
                break

    finally:
        # Clean up resources
        # Stop all video recorders
        recorder1_front.stop_recording()
        recorder1_rear.stop_recording()
        recorder1_left.stop_recording()
        recorder1_right.stop_recording()
        recorder2_front.stop_recording()
        recorder2_rear.stop_recording()
        recorder2_left.stop_recording()
        recorder2_right.stop_recording()
        
        # Destroy all camera sensors
        camera1_front.destroy()
        camera1_rear.destroy()
        camera1_left.destroy()
        camera1_right.destroy()
        camera2_front.destroy()
        camera2_rear.destroy()
        camera2_left.destroy()
        camera2_right.destroy()
        
        cv2.destroyAllWindows()
        
        # Restore asynchronous mode
        settings.synchronous_mode = False
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)

        for vehicle_id in ["vehicle1", "vehicle2"]:
            if vehicle_id in calibration_data_dict and calibration_data_dict[vehicle_id]:
                # Create separate file for each vehicle
                calibration_filename = f"{calibration_dir}/{vehicle_id}_calibration_base{base_idx}_layer{layer_num}_offset{offset_idx}_{weather_type}.json"
                with open(calibration_filename, 'w') as f:
                    json.dump(calibration_data_dict[vehicle_id], f, indent=4)
                print(f"Saved {vehicle_id} calibration data to: {calibration_filename}")
            else:
                print(f"Warning: No calibration data found for {vehicle_id}")


def read_spawn_indices_from_file(filename="processed_data_idx12.txt"):
    """Read Town names and corresponding vehicle spawn point indices from file"""
    
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    town_data = {}
    current_town = None
    
    for line in lines:
        if line.endswith('own12') or line.endswith('own13'):
            # This line contains Town name
            current_town = line
            town_data[current_town] = []
        elif current_town and line and not line.startswith('-'):
            # This line contains index values
            parts = line.split(',')
            if len(parts) == 4:
                indices = [int(p.strip()) for p in parts]
                town_data[current_town].append(indices)
    
    # Filter empty datasets
    town_data = {town: indices_list for town, indices_list in town_data.items() if indices_list}
    
    return town_data
   

def generate_offset_transforms(spawn_points, base_indices, base_idx):
    """Generate 6 groups of offset transforms based on base indices"""
    
    offset_transforms = []

    for group_idx in range(2):
        group_transforms = []
        
        if(base_idx<=55):
            offset_distances = [np.random.uniform(20, 40), np.random.uniform(-55, -35), np.random.uniform(20, 40), np.random.uniform(-55, -35)]
        elif(base_idx<=95):
            offset_distances = [np.random.uniform(25, 45), np.random.uniform(-65, -45), np.random.uniform(35, 55), np.random.uniform(-55, -35)]
        elif(base_idx<=171):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=250):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=266):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=296):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=335):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=408):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=437):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=493):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=541):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=605):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=635):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=667):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=702):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=766):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=793):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=825):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=846):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(35, 55), np.random.uniform(-70, -50), np.random.uniform(35, 55)]
        elif(base_idx<=888):
            offset_distances = [np.random.uniform(-70, -50), np.random.uniform(30, 50), np.random.uniform(-60, -40), np.random.uniform(40, 60)]
        elif(base_idx<=1098):
            offset_distances = [np.random.uniform(-66, -46), np.random.uniform(37,55), np.random.uniform(-64, -44), np.random.uniform(32, 50)]
        elif(base_idx<=1290):
            offset_distances = [np.random.uniform(-64, -44), np.random.uniform(32, 50), np.random.uniform(-66, -46), np.random.uniform(37,55)]
        elif(base_idx<=1438):
            offset_distances = [np.random.uniform(-66, -46), np.random.uniform(37,55), np.random.uniform(-64, -44), np.random.uniform(32, 50)]
        elif(base_idx<=1586):
            offset_distances = [np.random.uniform(-64, -44), np.random.uniform(32, 50), np.random.uniform(-66, -46), np.random.uniform(37,55)]
        elif(base_idx<=1651):
            offset_distances = [np.random.uniform(-66, -46), np.random.uniform(37,55), np.random.uniform(-64, -44), np.random.uniform(32, 50)]
        elif(base_idx<=1716):
            offset_distances = [np.random.uniform(-64, -44), np.random.uniform(32, 50), np.random.uniform(-66, -46), np.random.uniform(37,55)]
        elif(base_idx<=1972):
            offset_distances = [np.random.uniform(-60, -40), np.random.uniform(23, 43), np.random.uniform(-50, -30), np.random.uniform(33, 53)] if np.random.choice([True, False]) else [np.random.uniform(-50, -30), np.random.uniform(33, 53), np.random.uniform(-60, -40), np.random.uniform(23, 43)]
        else:
            transform1 = spawn_points[base_indices[0]]
            transform2 = spawn_points[base_indices[1]]
            transform3 = spawn_points[base_indices[2]]
            transform4 = spawn_points[base_indices[3]]

            def get_min_yaw_diff(yaw_a, yaw_b):
                return 180 - abs(abs(yaw_a - yaw_b) % 360 - 180)
            yaw1 = transform1.rotation.yaw
            yaw2 = transform2.rotation.yaw
            yaw3 = transform3.rotation.yaw
            yaw4 = transform4.rotation.yaw

            if get_min_yaw_diff(yaw1, yaw2) < 45 and get_min_yaw_diff(yaw3, yaw4) < 45:
                offset_distance1 = np.random.uniform(-56, -56)
                offset_distance3 = np.random.uniform(-56, -56)
            else:
                if get_min_yaw_diff(yaw1, yaw2) < 45:
                    offset_distance1 = np.random.uniform(-60, -60)
                else:
                    offset_distance1 = np.random.uniform(-50, -50)

                if get_min_yaw_diff(yaw3, yaw4) < 45:
                    offset_distance3 = np.random.uniform(-60, -60)
                else:
                    offset_distance3 = np.random.uniform(-50, -50)

            offset_distance2 = np.random.uniform(72, 72)
            offset_distance4 = np.random.uniform(72, 72)

            offset_distances = [offset_distance1, offset_distance2, offset_distance3, offset_distance4]

        for i, idx in enumerate(base_indices):
            base_transform = spawn_points[idx]
            
            # Calculate forward direction vector
            yaw = math.radians(base_transform.rotation.yaw)
            forward_vector = carla.Vector3D(
                x=math.cos(yaw),
                y=math.sin(yaw)
            )

            offset_distance = offset_distances[i]
            
            # Compute new location
            new_location = base_transform.location + forward_vector * offset_distance
            
            # Create new transform (keep original rotation)
            new_transform = carla.Transform(
                location=new_location,
                rotation=base_transform.rotation
            )
            group_transforms.append(new_transform)
        
        offset_transforms.append(group_transforms)
    
    return offset_transforms

def setup_vehicles_with_transforms(world, vehicle1_start_tf, vehicle1_dest_tf, 
                                 vehicle2_start_tf, vehicle2_dest_tf):
    map = world.get_map()
    blue_print_lib = world.get_blueprint_library()
    
    vehicle1_start_loc = vehicle1_start_tf.location
    vehicle1_start_loc.z += 2
    vehicle1_dest_loc = vehicle1_dest_tf.location
    vehicle1_speed = 40
    
    vehicle2_start_loc = vehicle2_start_tf.location
    vehicle2_start_loc.z += 2
    vehicle2_dest_loc = vehicle2_dest_tf.location
    vehicle2_speed = 40
    
    grp = GlobalRoutePlanner(map, 2.0)
    vehicle1_waypoints = grp.trace_route(vehicle1_start_loc, vehicle1_dest_loc)
    vehicle2_waypoints = grp.trace_route(vehicle2_start_loc, vehicle2_dest_loc)
    
    vehicle1_bp = blue_print_lib.find("vehicle.audi.tt")
    vehicle1 = world.spawn_actor(vehicle1_bp, vehicle1_start_tf)
    
    vehicle2_bp = blue_print_lib.find("vehicle.audi.tt")
    vehicle2 = world.spawn_actor(vehicle2_bp, vehicle2_start_tf)

    return (
        vehicle1, vehicle2, 
        vehicle1_start_loc, vehicle1_dest_loc, vehicle1_speed,
        vehicle2_start_loc, vehicle2_dest_loc, vehicle2_speed,
        map, vehicle1_waypoints, vehicle2_waypoints
    )

def main(base):
    # Read Town names and corresponding indices
    town_data = read_spawn_indices_from_file()
    if not town_data:
        print("Error: Failed to read valid Town data and indices from file")
        return
    
    print(f"Found {len(town_data)} Towns with data:")
    for town_name in town_data.keys():
        print(f"  {town_name}: {len(town_data[town_data[town_name]])} index groups")
    
    # Run simulation for each Town
    for town_name, spawn_indices in town_data.items():
        print(f"\n=== Processing Town: {town_name} ===")
        
        # Run simulation for each index group
        for base_indices in spawn_indices:
            print(f"\n=== Processing base group {base}, indices: {base_indices} ===")
            
            # Run simulation for each weather type
            for weather_name, weather_param in WEATHER_CONFIGS.items():
                print(f"\n=== Weather: {weather_name} ===")
                
                # Initialize CARLA, load target map and weather
                client, world = setup_carla(town_name, weather_param)
                
                
                spawn_points = world.get_map().get_spawn_points()

                first_spawn_point_idx = base_indices[0]
                spectator = world.get_spectator()
                first_spawn_transform = spawn_points[first_spawn_point_idx]
                        
                # Adjust spectator height and angle (lift up and tilt backward slightly)
                new_location = first_spawn_transform.location + carla.Location(z=10, x=-5)
                new_rotation = carla.Rotation(
                    pitch=-15,  # Look down slightly
                    yaw=first_spawn_transform.rotation.yaw,
                    roll=0
                )
                spectator_transform = carla.Transform(new_location, new_rotation)
                spectator.set_transform(spectator_transform)
                print(f"Spectator view set to spawn point {first_spawn_point_idx}")
                
                # Generate offset transforms first
                offset_groups = generate_offset_transforms(spawn_points, base_indices, base)
                
                layer_num = 0
                
                for iteration in range(1):
                    layer_num += 1

                    for group_idx, transforms in enumerate(offset_groups):
                        # Create session directory (contains Town name and weather)
                        session_name = f"{town_name}_{weather_name}_base{base}_layer{layer_num}_offset{group_idx+1}"
                        session_dir = os.path.join(output_dir, session_name)
                        os.makedirs(session_dir, exist_ok=True)
                        
                        print(f"\n--- {town_name} {weather_name} base group {base}, iteration {layer_num}, offset group {group_idx+1} (random map object occlusion enabled) ---")
                        print(f"Session directory: {session_dir}")
                        
                        # Extract spawn transforms
                        vehicle1_start_tf = transforms[0]
                        vehicle1_dest_tf = transforms[1]
                        vehicle2_start_tf = transforms[2]
                        vehicle2_dest_tf = transforms[3]
                        
                        # Spawn vehicles and generate routes
                        vehicle1, vehicle2, v1_start, v1_dest, v1_speed, v2_start, v2_dest, v2_speed, _, v1_waypoints, v2_waypoints = setup_vehicles_with_transforms(
                            world, vehicle1_start_tf, vehicle1_dest_tf, vehicle2_start_tf, vehicle2_dest_tf)
                        
                        # Initialize PID controllers
                        controller1, controller2 = setup_controllers(vehicle1, vehicle2)
                        
                        # Launch simulation loop
                        run_simulation(world, vehicle1, vehicle1_start_tf, vehicle2, vehicle2_start_tf, controller1, controller2, 
                                    v1_waypoints, v2_waypoints, v1_speed, v2_speed, 
                                    base, layer_num, group_idx+1, client, session_dir, town_name, weather_name)
                        
                        # Destroy vehicle actors after simulation
                        vehicle1.destroy()
                        vehicle2.destroy()
                        
                        time.sleep(2)
                    

    
    print("All Towns and weather configurations processed")

if __name__ == "__main__":
    import sys
    # Read base value from command line argument, default to 1 if no input
    if len(sys.argv) > 1:
        base = int(sys.argv[1])
    else:
        base = 1
    main(base)
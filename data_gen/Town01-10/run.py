import psutil
import subprocess
import time
import os
import signal

# CARLA executable file path
carla_path = "/path/to/your/CARLA_Latest/CarlaUE4.exe"

def restart_carla():
    """Restart CARLA process"""
    print("Shutting down CARLA process...")
    
    # Close existing CARLA processes
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Terminating CARLA process: PID {proc.info['pid']}")
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
    
    # Wait for processes to fully close
    time.sleep(5)
    
    # Force kill any remaining processes
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Force killing CARLA process: PID {proc.info['pid']}")
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
    
    time.sleep(3)
    
    # Launch CARLA again
    print("Starting CARLA...")
    try:
        subprocess.Popen(carla_path)
        print("CARLA launched, waiting 10 seconds for full startup...")
        time.sleep(10)  # Wait for CARLA to finish initialization
    except Exception as e:
        print(f"Error occurred while starting CARLA: {e}")
    
    return True

def read_two_lines(filename="processed_data_idx.txt"):
    """Read two lines of data (one Town name and a set of indices) from file"""
    try:
        with open(filename, 'r') as f:
            #lines = [line.strip() for line in f if line.strip()]
            lines = [line.strip() for line in f]
        
        return lines
    except Exception as e:
        print(f"Error reading file: {e}")
        return []

def create_temp_file(town_line, indices_line, temp_filename="temp_spawn_indices.txt"):
    """Create temporary file containing two lines of data to process currently"""
    try:
        with open(temp_filename, 'w') as f:
            f.write(town_line + '\n')
            f.write(indices_line + '\n')
        print(f"Temporary file created: {temp_filename}")
        return True
    except Exception as e:
        print(f"Error creating temporary file: {e}")
        return False

def modify_generate_to_read_temp_file():
    """Modify generate.py to read temporary file instead of original file"""
    # No need to edit original file, we handle it at runtime
    pass

def run_generate_with_temp_file(base):
    """Run modified generate.py and pass base parameter"""
    try:
        # Modify file name inside generate.py
        with open('generate.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Temporarily replace file name
        modified_content = content.replace('filename="processed_data_idx.txt"', 'filename="temp_spawn_indices.txt"')
        
        # Write to temporary script file
        with open('generate_temp.py', 'w', encoding='utf-8') as f:
            f.write(modified_content)
        
        # Execute modified script with base argument
        print(f"Starting simulation script, base parameter: {base}")
        result = subprocess.run(['python', 'generate_temp.py', str(base)], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("Simulation script executed successfully")
        else:
            print(f"Simulation script execution failed, error log: {result.stderr}")
        
        # Remove temporary files
        try:
            os.remove('generate_temp.py')
            os.remove('temp_spawn_indices.txt')
        except:
            pass
            
        return result.returncode == 0
        
    except Exception as e:
        print(f"Error running simulation script: {e}")
        return False

def close_carla():
    """Shut down CARLA process"""
    print("\nShutting down CARLA process...")
    
    # Close existing CARLA processes
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Terminating CARLA process: PID {proc.info['pid']}")
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
    
    # Wait for processes to fully close
    time.sleep(5)
    
    # Force kill any remaining processes
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Force killing CARLA process: PID {proc.info['pid']}")
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
    
    print("CARLA processes have been fully terminated")
    
def main_controller():
    try:
        """Main control function"""
        # Read all lines
        all_lines = read_two_lines("processed_data_idx.txt")
        
        if not all_lines:
            print("Error: Failed to load processed_data_idx.txt file")
            return
        
        print(f"Total lines found: {len(all_lines)}, total data groups: {len(all_lines)//2}")
        
        # Process data in groups of two lines
        for i in range(0, len(all_lines), 2):
            if i + 1 >= len(all_lines):
                print("Warning: The last line has no matching index line, skip this entry")
                break
                
            town_line = all_lines[i]
            indices_line = all_lines[i + 1]
            
            # Calculate current group number
            current_base = i//2 + 1
            
            print(f"\n{'='*60}")
            print(f"Processing group {current_base} (i={i}):")
            print(f"Town: {town_line}")
            print(f"Indices: {indices_line}")
            print(f"{'='*60}")
            
            # Create temporary file
            if not create_temp_file(town_line, indices_line):
                print("Failed to create temporary file, skip this data group")
                continue
            
            # Restart CARLA
            print("\nPreparing to restart CARLA...")
            if not restart_carla():
                print("CARLA restart failed, skip this data group")
                continue
            
            # Wait for CARLA full initialization
            print("Waiting for CARLA to fully launch...")
            time.sleep(15)
            
            # Run simulation script with current_base parameter
            print(f"\nStarting simulation, base parameter: {current_base}")
            start_time = time.time()
            
            success = run_generate_with_temp_file(current_base)
            
            end_time = time.time()
            execution_time = end_time - start_time
            print(f"Simulation runtime: {execution_time:.2f} seconds")
            
            if success:
                print("✓ This data group processed successfully")
            else:
                print("✗ This data group processing failed")
            
            # Pause for a while after each group completes
            print("Wait 5 seconds before processing next data group...")
            time.sleep(5)
        
        print("\nAll data groups have been processed!")
    finally:
        # Ensure CARLA is closed regardless of program exit status
        close_carla()

if __name__ == "__main__":
    main_controller()
import psutil
import subprocess
import time
import os
import signal

# CARLA executable path
carla_path = "/path/to/your/CARLA_Latest/CarlaUE4.exe"

def restart_carla():
    """Restart CARLA process"""
    print("Closing CARLA process...")
    
    # Close existing CARLA processes
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Closing CARLA process: PID {proc.info['pid']}")
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
    
    # Wait for process to fully close
    time.sleep(5)
    
    # Ensure processes are terminated
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Force kill CARLA process: PID {proc.info['pid']}")
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
    
    time.sleep(3)
    
    # Restart CARLA
    print("Launching CARLA...")
    try:
        subprocess.Popen(carla_path)
        print("CARLA launched, waiting 10s for initialization...")
        time.sleep(10)  # Wait for CARLA to fully load
    except Exception as e:
        print(f"Error launching CARLA: {e}")
    
    return True

def read_two_lines(filename="processed_data_idx12.txt"):
    """Read two lines of data (one Town name and one index set) from file"""
    try:
        with open(filename, 'r') as f:
            #lines = [line.strip() for line in f if line.strip()]
            lines = [line.strip() for line in f]
        return lines
    except Exception as e:
        print(f"Error reading file: {e}")
        return []

def create_temp_file(town_line, indices_line, temp_filename="temp_spawn_indices12.txt"):
    """Create temp file containing current two lines to process"""
    try:
        with open(temp_filename, 'w') as f:
            f.write(town_line + '\n')
            f.write(indices_line + '\n')
        print(f"Created temp file: {temp_filename}")
        return True
    except Exception as e:
        print(f"Error creating temp file: {e}")
        return False

def modify_generate_to_read_temp_file():
    """Modify generate12.py to read temp file instead of original file"""
    # No actual file modification here, handle during runtime
    pass

def run_generate_with_temp_file(base):
    """Run modified generate12.py with base argument passed"""
    try:
        # Modify filename inside generate12.py
        with open('generate12.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Temporarily replace filename string
        modified_content = content.replace('filename="processed_data_idx12.txt"', 'filename="temp_spawn_indices12.txt"')
        
        # Write to temporary script file
        with open('generate12_temp.py', 'w', encoding='utf-8') as f:
            f.write(modified_content)
        
        # Execute modified script with base parameter
        print(f"Starting simulation script, base arg: {base}")
        result = subprocess.run(['python', 'generate12_temp.py', str(base)], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("Simulation script executed successfully")
        else:
            print(f"Simulation script failed, error log: {result.stderr}")
        
        # Clean up temporary files
        try:
            os.remove('generate12_temp.py')
            os.remove('temp_spawn_indices12.txt')
        except:
            pass
            
        return result.returncode == 0
        
    except Exception as e:
        print(f"Error running simulation script: {e}")
        return False

def close_carla():
    """Terminate all CARLA processes"""
    print("\nClosing CARLA processes...")
    
    # Close existing CARLA processes
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Closing CARLA process: PID {proc.info['pid']}")
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
    
    # Wait for process to fully close
    time.sleep(5)
    
    # Ensure processes are terminated
    for proc in psutil.process_iter(['pid', 'name']):
        if 'CarlaUE4' in proc.info['name']:
            print(f"Force kill CARLA process: PID {proc.info['pid']}")
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
    
    print("All CARLA processes fully terminated")
    
def main_controller():
    try:
        """Main controller function"""
        # Read all lines from file
        all_lines = read_two_lines("processed_data_idx12.txt")
        
        if not all_lines:
            print("ERROR: Failed to load processed_data_idx12.txt")
            return
        
        print(f"Total lines loaded: {len(all_lines)}, total data groups: {len(all_lines)//2}")
        
        # Process data in groups of two lines
        for i in range(0, len(all_lines), 2):
            if i + 1 >= len(all_lines):
                print("WARNING: Last line missing matching index line, skip")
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
                print("Failed to create temp file, skip this group")
                continue
            
            # Restart CARLA
            print("\nPreparing to restart CARLA...")
            if not restart_carla():
                print("CARLA restart failed, skip this group")
                continue
            
            # Wait for CARLA full initialization
            print("Waiting for CARLA full startup...")
            time.sleep(15)
            
            # Launch simulation script with current_base argument
            print(f"\nStart simulation run, base parameter: {current_base}")
            start_time = time.time()
            
            success = run_generate_with_temp_file(current_base)
            
            end_time = time.time()
            execution_time = end_time - start_time
            print(f"Simulation runtime: {execution_time:.2f} seconds")
            
            if success:
                print("✓ This data group processed successfully")
            else:
                print("✗ This data group processing failed")
            
            # Short pause before next group
            print("Wait 5 seconds before processing next group...")
            time.sleep(5)
        
        print("\nAll data groups processing completed!")
    finally:
        # Force close CARLA no matter program exit status
        close_carla()

if __name__ == "__main__":
    main_controller()
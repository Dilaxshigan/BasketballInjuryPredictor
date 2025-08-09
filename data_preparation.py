import pandas as pd
import numpy as np

def load_sample_data():
    """Create sample dataset based on research form"""
    data = {
        'position': ['Point Guard', 'Small Forward', 'Center', 'Shooting Guard', 'Power Forward'],
        'weekly_sprints': [20, 15, 10, 25, 18],
        'sprint_distance': [25, 20, 15, 30, 22],
        'sprint_intensity': [6, 5, 4, 7, 5],
        'weekly_jumps': [100, 80, 60, 120, 90],
        'jump_intensity': [5, 4, 3, 6, 4],
        'weekly_running': [15, 12, 8, 18, 10],
        'running_intensity': [7, 6, 5, 8, 6],
        'fatigue_level': [6, 5, 4, 7, 5],
        'sleep_quality': [4, 5, 3, 3, 4],
        'stress_level': [4, 3, 2, 5, 3],
        'injury_history': [1, 0, 1, 1, 0],
        'injury_occurred': [1, 0, 1, 1, 0]  # target
    }
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = load_sample_data()
    print("Sample Data Loaded:")
    print(df.head())
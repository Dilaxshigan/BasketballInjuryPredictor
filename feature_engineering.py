import pandas as pd


def calculate_ewma_acwr(df, lambda_val=0.2):
    """Calculate EWMA-based ACWR metrics"""
    df = df.copy()

    # Calculate acute load (last week)
    df['acute_load'] = (
            (df['weekly_sprints'] * df['sprint_distance'] * (df['sprint_intensity'] / 10)) +
            (df['weekly_jumps'] * (df['jump_intensity'] / 10)) +
            (df['weekly_running'] * (df['running_intensity'] / 10))
    )

    # Initialize chronic load (4-week average)
    df['chronic_load'] = df['acute_load'].mean()

    # Calculate EWMA chronic load
    df['ewma_chronic'] = df['acute_load'].ewm(alpha=lambda_val, adjust=False).mean()

    # Calculate ACWR
    df['acwr'] = df['acute_load'] / df['ewma_chronic']

    # TEMPORARY: Print first 5 ACWR scores
    print("\nSample ACWR Scores:")
    print(df[['acwr']].head())

    return df


def create_features(df):
    """Create basic features needed for modeling"""
    df = df.copy()

    # Only include position features if column exists
    if 'position' in df.columns:
        df = pd.get_dummies(df, columns=['position'], prefix='pos', drop_first=True)

    return df
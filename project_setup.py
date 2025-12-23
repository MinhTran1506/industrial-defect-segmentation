"""
Industrial Defect Segmentation - Project Setup
Creates the complete directory structure for the research project
"""

import os

def create_project_structure():
    """Create the complete project directory structure"""
    
    directories = [
        '.',
        './datasets',
        './datasets/KolektorSDD',
        './datasets/NEU_Seg',
        './models',
        './models/teacher',
        './models/student',
        './models/backbone',
        './distillation',
        './utils',
        './experiments',
        './experiments/baseline',
        './experiments/distilled',
        './experiments/configs',
        './results',
        './results/figures',
        './results/tables',
        './results/checkpoints',
        './paper',
        './logs',
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        # Create __init__.py for Python packages
        if './' in directory and directory != './datasets' and not directory.endswith(('figures', 'tables', 'checkpoints', 'paper', 'logs')):
            init_file = os.path.join(directory, '__init__.py')
            if not os.path.exists(init_file):
                with open(init_file, 'w') as f:
                    f.write(f'"""Package: {os.path.basename(directory)}"""\n')
    
    print("✅ Project structure created successfully!")
    print("\nDirectory structure:")
    for directory in directories:
        level = directory.count('/')
        indent = '  ' * level
        folder_name = os.path.basename(directory)
        print(f"{indent}📁 {folder_name}")

if __name__ == "__main__":
    create_project_structure()
"""
Configuration — centralised hyperparameters for both approaches.
"""

class Config:
    NUM_CLASSES   = 10
    IMG_SIZE   = (96, 96)   
    VAL_SPLIT     = 0.15         
    TEST_SPLIT    = 0.15         
    SEED          = 42

    CLASSES = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]

    # Choices: "ResNet50" | "VGG16" | "EfficientNetB0" | "MobileNetV1"
    BACKBONE      = "MobileNetV1"

    # Training (Approach 2 – End-to-End) 
    EPOCHS     = 10
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-4
    FINE_TUNE_LR  = 1e-5          

    # ML Classifiers (Approach 1) 
    SVM_KERNEL    = "linear"
    SVM_C         = 1.0
    LR_C          = 1.0          
    LR_MAX_ITER   = 1000

    # Paths
    OUTPUT_DIR    = "outputs"
    CHECKPOINT_DIR = "checkpoints"

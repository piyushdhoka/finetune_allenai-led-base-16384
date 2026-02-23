from datasets import load_dataset

def load_govreport_dataset():
    """
    Loads the GovReport dataset from Hugging Face for long document summarization.
    """
    print("Loading GovReport dataset...")
    try:
        ds = load_dataset("ccdv/govreport-summarization")
        print(f"Dataset successfully loaded: {ds}")
        
        # Display sample information
        if "train" in ds:
            print("\nSample Training Data Info:")
            print(f"Number of training samples: {len(ds['train'])}")
            print("First item keys:", ds['train'][0].keys())
        
        return ds
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

if __name__ == "__main__":
    load_govreport_dataset()

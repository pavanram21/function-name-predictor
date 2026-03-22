import pandas as pd
import random

# Possible values
parameter_types_list = [
    ["int", "int"],
    ["float", "float"],
    ["str", "str"],
    ["int"],
    ["str"],
    ["list"],
    ["dict"],
]

operations = {
    "addition": "add_numbers",
    "subtraction": "subtract_numbers",
    "multiplication": "multiply_numbers",
    "division": "divide_numbers",
    "concatenation": "concat_strings",
    "sorting": "sort_list",
    "search": "search_element",
    "filter": "filter_data",
}

return_types = {
    "addition": "int",
    "subtraction": "int",
    "multiplication": "int",
    "division": "float",
    "concatenation": "str",
    "sorting": "list",
    "search": "bool",
    "filter": "list",
}

def generate_sample():
    operation = random.choice(list(operations.keys()))
    
    return {
        "num_parameters": random.choice([1, 2]),
        "parameter_types": random.choice(parameter_types_list),
        "return_type": return_types[operation],
        "operation_type": operation,
        "function_name": operations[operation]
    }

def create_dataset(n=1000):
    data = [generate_sample() for _ in range(n)]
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    df = create_dataset(1000)
    df.to_csv("data/dataset.csv", index=False)
    print("Dataset created successfully!")
# Step 1: Install Required Libraries
# Open the VS Code terminal and type the following commands to install the required libraries.

# Install pip (if not already installed)
# Run this in the terminal to upgrade pip to the latest version
# pip install --upgrade pip

# Install the required libraries
# Run this in the terminal
# pip install torch transformers

# Step 2: Import Libraries
# In this step, we'll import the necessary libraries.

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Step 3: Load Pre-trained Model and Tokenizer
# We'll use the GPT-2 model, which is a well-known language model that can generate text.

# Load the GPT-2 tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Load the GPT-2 model. Using 'from_pretrained' allows us to use a pre-trained version of the model.
# The parameter "use_cache=False" allows us to use the CPU more efficiently.
model = AutoModelForCausalLM.from_pretrained("gpt2")

# Step 4: Generate Text from the Model
# Now, we want the model to generate text based on a given prompt. We'll ask for user input.

# Get input from the user. This is the prompt we'll give to the language model.
user_input = input("Enter your prompt: ")

# Tokenize the input. This converts the text into tokens that the model can understand.
input_tokens = tokenizer.encode(user_input, return_tensors="pt")

# Generate output tokens. This is where the model generates the response.
# We use 'max_length' to define how long the output can be.
output_tokens = model.generate(input_tokens, max_length=50)

# Decode the output tokens to get the text.
output_text = tokenizer.decode(output_tokens[0], skip_special_tokens=True)

# Print the generated text.
print("Generated Response:", output_text)

# Step 5: Tips for Running this on CPU
# Since this model is being run on CPU, it might take some time to generate a response.
# Be patient while the model loads and processes your input.

# Summary of Commands to Run in VS Code Terminal
# 1. pip install --upgrade pip (if you haven't already)
# 2. pip install torch transformers
# 3. Run the script by typing: python filename.py (replace filename.py with your actual script name)

# Step 6: Running the Program
# - Save this script as 'mini_llm.py' in VS Code.
# - Open the terminal and run: python mini_llm.py
# - Enter a prompt when asked, and see what the model generates!

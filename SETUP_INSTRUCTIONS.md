# Setup Instructions for Embedding Generation

## Quick Setup

Run these commands in your terminal:

```bash
cd /Users/unbxd/Documents/playground/workplace/promptui-ai-engine

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Or install just what you need for embeddings
pip install openai numpy python-dotenv
```

## Then Run

```bash
# Make sure you have OPENAI_API_KEY in .env file
python scripts/generate_embeddings.py
```

## Alternative: Install Without Venv

If venv has issues, you can install globally (not recommended):

```bash
pip3 install openai numpy python-dotenv
python3 scripts/generate_embeddings.py
```

## Check Installation

```bash
python -c "import openai; print('✅ OpenAI installed')"
python -c "import numpy; print('✅ NumPy installed')"
```


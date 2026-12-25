Instructions to create VENV and run using that environment:

"""
uv venv && uv pip install -r requirements.txt && uv pip check && .venv/bin/python --version && git status --short
"""
 


To create the data in the SQL  dB first run the following:
"""
cd /Users/apple/Documents/Dev_Stuff/OrderSaathi
source .venv/bin/activate
python -m app.seed
"""




# ============ SETUP INSTRUCTIONS & EXAMPLES ============

def setup_instructions():
    """Print setup instructions for users"""
    
    instructions = """
    ╔══════════════════════════════════════════════════════════════╗
    ║          FORM 2307 OCR SYSTEM - SETUP GUIDE                  ║
    ╚══════════════════════════════════════════════════════════════╝
    
    📋 STEP 1: Google Sheets Setup
    ─────────────────────────────────────────────────────────────
    1. Go to: https://console.cloud.google.com/
    2. Create new project or select existing
    3. Enable Google Sheets API
    4. Create Service Account:
       - Go to "Credentials" → "Create Credentials" → "Service Account"
       - Download JSON key file
    5. Share your Google Sheet with the service account email
       (found in the JSON file)
    
    📋 STEP 2: Email Setup (Gmail)
    ─────────────────────────────────────────────────────────────
    1. Enable 2-Factor Authentication on Gmail
    2. Generate App Password:
       - Go to: myaccount.google.com/apppasswords
       - Create password for "Mail"
       - Use this password (not your regular password)
    
    📋 STEP 3: Install Required Packages
    ─────────────────────────────────────────────────────────────
    !pip install google-auth google-auth-oauthlib google-auth-httplib2
    !pip install google-api-python-client
    
    📋 STEP 4: Configuration
    ─────────────────────────────────────────────────────────────
    See example code below for usage
    """
    
    print(instructions)


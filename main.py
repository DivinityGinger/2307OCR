import cv2
import numpy as np
import pytesseract
from PIL import Image
import easyocr
import re
import os
import pandas as pd
from pdf2image import convert_from_path
from datetime import datetime

class Form2307OCRHybrid:
    """
    Enhanced OCR system for Form 2307 with real-time ledger comparison
    """
    # Base sample image dimensions
    SAMPLE_W = 1242
    SAMPLE_H = 1655

    # Region coordinates (x1, y1, x2, y2)
    REGIONS = {
        "period_from": (150, 160, 420, 240),
        "period_to": (420, 160, 700, 240),
        "cert_no": (850, 120, 1230, 210),
        
        "payee_tin": (150, 260, 950, 330),
        "payee_name": (150, 330, 1100, 410),
        "payee_address": (150, 410, 1100, 480),
        
        "payor_tin": (150, 530, 950, 600),
        "payor_name": (150, 600, 1100, 670),
        "payor_address": (150, 670, 1100, 740),
        
        "atc": (150, 820, 380, 915),
        "amount_total": (980, 820, 1130, 915),
        "tax_withheld": (1130, 820, 1240, 915),
    }

    def __init__(self, use_easyocr=True, lang_list=['en']):
        self.use_easyocr = use_easyocr
        if use_easyocr:
            self.reader = easyocr.Reader(lang_list, gpu=False)
        
        self.tess_configs = {
            'tin': "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789-",
            'alpha_num': "--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-/.()",
            'amount': "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789,.₱P ",
            'default': "--oem 3 --psm 6"
        }

    def pdf_to_images(self, pdf_path, dpi=300):
        """Convert PDF to images"""
        try:
            images = convert_from_path(pdf_path, dpi=dpi)
            return images
        except Exception as e:
            print(f"PDF conversion error: {e}")
            return []

    def load_image(self, path_or_pil):
        """Load image from file path, PIL Image, or numpy array"""
        if isinstance(path_or_pil, str):
            img = cv2.imread(path_or_pil)
            if img is None:
                pil = Image.open(path_or_pil).convert("RGB")
                return np.array(pil)[:, :, ::-1]
            return img
        elif hasattr(path_or_pil, "mode"):  # PIL Image
            arr = np.array(path_or_pil)
            if len(arr.shape) == 2:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            return arr[:, :, ::-1]
        else:
            return path_or_pil

    def preprocess_image(self, img_bgr, upscale=True):
        """Advanced image preprocessing for better OCR accuracy"""
        if len(img_bgr.shape) == 2:
            gray = img_bgr
        else:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Upscale for small images
        if upscale:
            h, w = gray.shape[:2]
            scale = 1.5 if min(h, w) < 1500 else 1.0
            if scale != 1.0:
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Denoise while preserving edges
        denoise = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

        # Adaptive threshold
        thresh_inv = cv2.adaptiveThreshold(denoise, 255,
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY_INV, 35, 15)

        # Remove horizontal lines
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        detected_horiz = cv2.morphologyEx(thresh_inv, cv2.MORPH_OPEN, horiz_kernel, iterations=1)

        # Remove vertical lines
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        detected_vert = cv2.morphologyEx(thresh_inv, cv2.MORPH_OPEN, vert_kernel, iterations=1)

        no_lines = cv2.subtract(thresh_inv, detected_horiz)
        no_lines = cv2.subtract(no_lines, detected_vert)

        # Small closing to reconnect characters
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        final = cv2.morphologyEx(no_lines, cv2.MORPH_CLOSE, kernel_close, iterations=1)

        # Invert: black text on white background
        final_inv = cv2.bitwise_not(final)

        return final_inv

    def scale_region(self, region, img_w, img_h):
        """Scale region coordinates to actual image size"""
        x1, y1, x2, y2 = region
        sx = img_w / self.SAMPLE_W
        sy = img_h / self.SAMPLE_H
        return (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))

    def crop(self, img, region):
        """Crop image to region with boundary checks"""
        x1, y1, x2, y2 = region
        h, w = img.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        return img[y1:y2, x1:x2]

    def ocr_tesseract(self, img_gray_or_bgr, config=None):
        """Run Tesseract OCR"""
        if len(img_gray_or_bgr.shape) == 2:
            pil = Image.fromarray(img_gray_or_bgr)
        else:
            pil = Image.fromarray(cv2.cvtColor(img_gray_or_bgr, cv2.COLOR_BGR2RGB))
        
        try:
            raw = pytesseract.image_to_data(pil, output_type=pytesseract.Output.DICT, 
                                           config=config or self.tess_configs['default'])
            text = " ".join([t for t in raw['text'] if t.strip()])
            
            confs = [float(c) for c in raw['conf'] if str(c).replace('.','').replace('-','').isdigit() and float(c) >= 0]
            avg_conf = float(np.mean(confs)) if confs else 0.0
            
            return text.strip(), avg_conf
        except Exception as e:
            return "", 0.0

    def ocr_easyocr(self, img_gray_or_bgr):
        """Run EasyOCR"""
        if not self.use_easyocr:
            return "", 0.0
        
        if len(img_gray_or_bgr.shape) == 3 and img_gray_or_bgr.shape[2] == 3:
            img_rgb = cv2.cvtColor(img_gray_or_bgr, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img_gray_or_bgr
        
        try:
            res = self.reader.readtext(img_rgb, detail=1, paragraph=True)
            if not res:
                return "", 0.0
            
            texts = [r[1] for r in res]
            confs = [r[2] for r in res]
            return " ".join(texts).strip(), (float(np.mean(confs)) * 100.0) if confs else 0.0
        except Exception as e:
            return "", 0.0

    def hybrid_ocr(self, region_img, expected_type='default'):
        """Run both OCR engines and choose best result"""
        img_for_ocr = region_img.copy()

        tess_cfg = self.tess_configs.get(expected_type, self.tess_configs['default'])
        t_text, t_conf = self.ocr_tesseract(img_for_ocr, config=tess_cfg)
        e_text, e_conf = self.ocr_easyocr(img_for_ocr)

        t_conf_n = float(t_conf) if t_conf is not None else 0.0
        e_conf_n = float(e_conf) if e_conf is not None else 0.0

        chosen_text = t_text
        chosen_by = 'tesseract'
        chosen_conf = t_conf_n

        # Choose better result based on confidence and length
        if e_text and (e_conf_n - t_conf_n) > 10:
            chosen_text = e_text
            chosen_by = 'easyocr'
            chosen_conf = e_conf_n
        elif e_text and t_text:
            score_t = (len(t_text) + 1) * (t_conf_n + 1)
            score_e = (len(e_text) + 1) * (e_conf_n + 1)
            if score_e > score_t:
                chosen_text = e_text
                chosen_by = 'easyocr'
                chosen_conf = e_conf_n
        elif e_text and not t_text:
            chosen_text = e_text
            chosen_by = 'easyocr'
            chosen_conf = e_conf_n

        return {
            "text": chosen_text.strip(),
            "tesseract_text": t_text.strip(),
            "easyocr_text": e_text.strip(),
            "tesseract_conf": t_conf_n,
            "easyocr_conf": e_conf_n,
            "chosen_by": chosen_by,
            "chosen_conf": chosen_conf
        }

    def clean_amount(self, s):
        """Extract numeric amount from text"""
        if not s:
            return None
        s = s.replace(' ', '').replace('PHP', '').replace('P', '').replace('₱', '')
        s = s.replace(',', '')
        match = re.search(r'(\d+(?:\.\d+)?)', s)
        return match.group(1) if match else None

    def extract_tin(self, s):
        """Extract TIN from text"""
        if not s:
            return None
        s = s.replace(' ', '').replace('_', '-')
        
        # Try standard format: XXX-XXX-XXX-XXX
        m = re.search(r'(\d{3}[-\s]?\d{3}[-\s]?\d{3}[-\s]?\d{3,5})', s)
        if m:
            return m.group(1).replace(' ', '-')
        
        # Fallback: continuous digits
        m2 = re.search(r'(\d{9,14})', s)
        return m2.group(1) if m2 else None

    def process_image_file(self, image_path_or_pil, save_debug=False):
        """Process a single Form 2307 image/PDF and extract all fields"""
        raw_img = self.load_image(image_path_or_pil)
        h, w = raw_img.shape[:2]

        preproc = self.preprocess_image(raw_img, upscale=True)

        results = {}
        for fname, region in self.REGIONS.items():
            scaled = self.scale_region(region, w, h)
            cropped = self.crop(preproc, scaled)
            
            if cropped is None or cropped.size == 0:
                crop_raw = self.crop(raw_img, scaled)
                region_img = self.preprocess_image(crop_raw, upscale=True) if crop_raw is not None else np.zeros((50, 50), dtype=np.uint8)
            else:
                region_img = cropped

            # Determine expected type for OCR
            if 'tin' in fname:
                expected = 'tin'
            elif 'amount' in fname or 'tax' in fname:
                expected = 'amount'
            elif fname in ('cert_no',):
                expected = 'alpha_num'
            else:
                expected = 'default'

            ocr_out = self.hybrid_ocr(region_img, expected_type=expected)
            text = ocr_out['text']
            
            # Post-process based on field type
            if 'tin' in fname:
                parsed = self.extract_tin(text)
                results[fname] = {"raw": text, "value": parsed, **ocr_out}
            elif 'amount' in fname or 'tax' in fname:
                parsed = self.clean_amount(text)
                results[fname] = {"raw": text, "value": parsed, **ocr_out}
            else:
                results[fname] = {"raw": text, "value": text.strip() if text.strip() else None, **ocr_out}

            if save_debug:
                dbg_dir = "debug_regions"
                os.makedirs(dbg_dir, exist_ok=True)
                cv2.imwrite(os.path.join(dbg_dir, f"{fname}.png"), region_img)

        # Compose final fields
        fields = {
            "Period_From": results.get("period_from", {}).get("value"),
            "Period_To": results.get("period_to", {}).get("value"),
            "Certificate_No": results.get("cert_no", {}).get("value"),
            
            "Payee_TIN": results.get("payee_tin", {}).get("value"),
            "Payee_Name": results.get("payee_name", {}).get("value"),
            "Payee_Address": results.get("payee_address", {}).get("value"),
            
            "Payor_TIN": results.get("payor_tin", {}).get("value"),
            "Payor_Name": results.get("payor_name", {}).get("value"),
            "Payor_Address": results.get("payor_address", {}).get("value"),
            
            "ATC": results.get("atc", {}).get("value"),
            "Amount_Total": results.get("amount_total", {}).get("value"),
            "Tax_Withheld": results.get("tax_withheld", {}).get("value"),
        }

        # Calculate overall confidence
        confs = [v.get("chosen_conf", 0.0) for v in results.values() if v.get("chosen_conf") is not None]
        overall_conf = float(np.mean(confs)) if confs else 0.0

        return {
            "fields": fields,
            "detail": results,
            "overall_conf": overall_conf
        }

    def compare_with_ledger(self, extracted_data, ledger_df):
        """
        Compare extracted data with existing ledger
        Returns: dict with status, discrepancies, and match info
        """
        discrepancies = []
        match_found = False
        matched_row = None
        
        # Try to find matching record by TIN and Certificate Number
        cert_no = extracted_data['fields'].get('Certificate_No')
        payor_tin = extracted_data['fields'].get('Payor_TIN')
        payee_tin = extracted_data['fields'].get('Payee_TIN')
        
        # Search in ledger
        if cert_no and 'Certificate_No' in ledger_df.columns:
            matches = ledger_df[ledger_df['Certificate_No'].astype(str) == str(cert_no)]
            if not matches.empty:
                match_found = True
                matched_row = matches.iloc[0].to_dict()
                
                # Compare key fields
                amount_extracted = extracted_data['fields'].get('Amount_Total')
                amount_ledger = matched_row.get('Amount_Total')
                
                tax_extracted = extracted_data['fields'].get('Tax_Withheld')
                tax_ledger = matched_row.get('Tax_Withheld')
                
                if amount_extracted and amount_ledger:
                    if str(amount_extracted) != str(amount_ledger):
                        discrepancies.append({
                            'field': 'Amount_Total',
                            'extracted': amount_extracted,
                            'ledger': amount_ledger,
                            'type': 'mismatch'
                        })
                
                if tax_extracted and tax_ledger:
                    if str(tax_extracted) != str(tax_ledger):
                        discrepancies.append({
                            'field': 'Tax_Withheld',
                            'extracted': tax_extracted,
                            'ledger': tax_ledger,
                            'type': 'mismatch'
                        })
        
        return {
            'match_found': match_found,
            'matched_row': matched_row,
            'discrepancies': discrepancies,
            'status': 'match' if match_found and not discrepancies else 
                     'mismatch' if match_found and discrepancies else 
                     'new_entry'
        }

    def batch_process(self, folder, output_csv="form2307_results.csv", ledger_csv=None):
        """Process multiple Form 2307 files and optionally compare with ledger"""
        rows = []
        ledger_df = None
        
        if ledger_csv and os.path.exists(ledger_csv):
            ledger_df = pd.read_csv(ledger_csv)
            print(f"Loaded ledger with {len(ledger_df)} records")
        
        for root, dirs, files in os.walk(folder):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.pdf')):
                    full = os.path.join(root, f)
                    try:
                        if f.lower().endswith('.pdf'):
                            pages = self.pdf_to_images(full)
                            if not pages:
                                continue
                            pil = pages[0]
                            res = self.process_image_file(pil)
                        else:
                            res = self.process_image_file(full)
                        
                        row = {
                            "filename": f,
                            "overall_conf": res["overall_conf"],
                            **res["fields"]
                        }
                        
                        # Compare with ledger if available
                        if ledger_df is not None:
                            comparison = self.compare_with_ledger(res, ledger_df)
                            row['ledger_status'] = comparison['status']
                            row['discrepancies'] = len(comparison['discrepancies'])
                        
                        rows.append(row)
                        print(f"✓ Processed {f}: conf={res['overall_conf']:.1f}%")
                        
                    except Exception as e:
                        print(f"✗ Error processing {f}: {e}")
                        rows.append({"filename": f, "error": str(e)})
        
        df = pd.DataFrame(rows)
        df.to_csv(output_csv, index=False)
        print(f"\n✓ Saved results to {output_csv}")
        return df


# ============ USAGE EXAMPLES ============

# Example 1: Process single file
def test_single_file(file_path):
    """Test OCR on a single Form 2307 file"""
    print("Initializing OCR system...")
    ocr = Form2307OCRHybrid(use_easyocr=True)
    
    print(f"Processing: {file_path}")
    result = ocr.process_image_file(file_path, save_debug=True)
    
    print("\n" + "="*60)
    print("EXTRACTED FIELDS:")
    print("="*60)
    for key, value in result['fields'].items():
        print(f"{key:20}: {value}")
    
    print(f"\nOverall Confidence: {result['overall_conf']:.1f}%")
    
    return result


# Example 2: Batch process with ledger comparison
def batch_with_ledger(folder_path, ledger_csv_path):
    """Process multiple files and compare with existing ledger"""
    ocr = Form2307OCRHybrid(use_easyocr=True)
    df = ocr.batch_process(folder_path, 
                          output_csv="extracted_data.csv",
                          ledger_csv=ledger_csv_path)
    
    # Show summary
    print("\n" + "="*60)
    print("PROCESSING SUMMARY:")
    print("="*60)
    print(f"Total files processed: {len(df)}")
    
    if 'ledger_status' in df.columns:
        print(f"Matches found: {len(df[df['ledger_status'] == 'match'])}")
        print(f"Mismatches: {len(df[df['ledger_status'] == 'mismatch'])}")
        print(f"New entries: {len(df[df['ledger_status'] == 'new_entry'])}")
    
    return df


# Example 3: Simple 7-field extraction
def extract_core_fields(file_path):
    """Extract only the 7 core fields you need"""
    ocr = Form2307OCRHybrid(use_easyocr=True)
    result = ocr.process_image_file(file_path)
    
    core_data = {
        'billing_period_from': result['fields']['Period_From'],
        'billing_period_to': result['fields']['Period_To'],
        'company_tin': result['fields']['Payor_TIN'],
        'company_name': result['fields']['Payor_Name'],
        'client_tin': result['fields']['Payee_TIN'],
        'client_name': result['fields']['Payee_Name'],
        'total_amount': result['fields']['Amount_Total'],
        'tax_withheld': result['fields']['Tax_Withheld']
    }
    
    return core_data


# ============ GOOGLE SHEETS INTEGRATION ============

from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import json

class GoogleSheetsLedger:
    """Manage Form 2307 ledger in Google Sheets"""
    
    def __init__(self, credentials_path, spreadsheet_id):
        """
        Initialize with service account credentials
        
        Args:
            credentials_path: Path to Google service account JSON
            spreadsheet_id: Your Google Sheets ID (from URL)
        """
        self.spreadsheet_id = spreadsheet_id
        self.scopes = ['https://www.googleapis.com/auth/spreadsheets']
        
        try:
            self.creds = service_account.Credentials.from_service_account_file(
                credentials_path, scopes=self.scopes)
            self.service = build('sheets', 'v4', credentials=self.creds)
            print("✓ Connected to Google Sheets")
        except Exception as e:
            print(f"✗ Google Sheets connection failed: {e}")
            self.service = None
    
    def read_ledger(self, sheet_name='Form2307'):
        """Read current ledger data from Google Sheets"""
        try:
            result = self.service.spreadsheets().values().get(
                spreadsheetId=self.spreadsheet_id,
                range=f'{sheet_name}!A:N'
            ).execute()
            
            values = result.get('values', [])
            if not values:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(values[1:], columns=values[0])
            print(f"✓ Read {len(df)} records from Google Sheets")
            return df
        
        except HttpError as e:
            print(f"✗ Error reading sheet: {e}")
            return pd.DataFrame()
    
    def append_row(self, data_dict, sheet_name='Form2307'):
        """Add new row to Google Sheets"""
        try:
            # Expected column order
            columns = [
                'Date_Processed', 'Certificate_No', 'Period_From', 'Period_To',
                'Payor_TIN', 'Payor_Name', 'Payee_TIN', 'Payee_Name',
                'ATC', 'Amount_Total', 'Tax_Withheld', 'Status', 'Confidence', 'Source_File'
            ]
            
            # Build row with timestamp
            row = [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
            row.extend([data_dict.get(col, '') for col in columns[1:]])
            
            body = {'values': [row]}
            
            result = self.service.spreadsheets().values().append(
                spreadsheetId=self.spreadsheet_id,
                range=f'{sheet_name}!A:N',
                valueInputOption='USER_ENTERED',
                body=body
            ).execute()
            
            print(f"✓ Added row to Google Sheets")
            return result
        
        except HttpError as e:
            print(f"✗ Error appending row: {e}")
            return None
    
    def update_row(self, row_number, data_dict, sheet_name='Form2307'):
        """Update existing row in Google Sheets"""
        try:
            columns = [
                'Date_Processed', 'Certificate_No', 'Period_From', 'Period_To',
                'Payor_TIN', 'Payor_Name', 'Payee_TIN', 'Payee_Name',
                'ATC', 'Amount_Total', 'Tax_Withheld', 'Status', 'Confidence', 'Source_File'
            ]
            
            row = [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
            row.extend([data_dict.get(col, '') for col in columns[1:]])
            
            body = {'values': [row]}
            
            result = self.service.spreadsheets().values().update(
                spreadsheetId=self.spreadsheet_id,
                range=f'{sheet_name}!A{row_number}:N{row_number}',
                valueInputOption='USER_ENTERED',
                body=body
            ).execute()
            
            print(f"✓ Updated row {row_number} in Google Sheets")
            return result
        
        except HttpError as e:
            print(f"✗ Error updating row: {e}")
            return None
    
    def find_row_by_cert(self, cert_no, sheet_name='Form2307'):
        """Find row number by certificate number"""
        df = self.read_ledger(sheet_name)
        if df.empty:
            return None
        
        matches = df[df['Certificate_No'] == str(cert_no)]
        if not matches.empty:
            return matches.index[0] + 2  # +2 for header and 0-indexing
        return None
    
    def highlight_discrepancy(self, row_number, sheet_name='Form2307'):
        """Highlight row with discrepancy in red"""
        try:
            requests = [{
                'repeatCell': {
                    'range': {
                        'sheetId': 0,  # Adjust if needed
                        'startRowIndex': row_number - 1,
                        'endRowIndex': row_number,
                    },
                    'cell': {
                        'userEnteredFormat': {
                            'backgroundColor': {
                                'red': 1.0,
                                'green': 0.8,
                                'blue': 0.8
                            }
                        }
                    },
                    'fields': 'userEnteredFormat.backgroundColor'
                }
            }]
            
            body = {'requests': requests}
            self.service.spreadsheets().batchUpdate(
                spreadsheetId=self.spreadsheet_id,
                body=body
            ).execute()
            
            print(f"✓ Highlighted row {row_number}")
        except HttpError as e:
            print(f"✗ Error highlighting row: {e}")


# ============ EMAIL ALERTS ============

class EmailAlerts:
    """Send email notifications for discrepancies"""
    
    def __init__(self, smtp_server, smtp_port, sender_email, sender_password):
        """
        Initialize email settings
        
        For Gmail:
            smtp_server = 'smtp.gmail.com'
            smtp_port = 587
            Use App Password, not regular password
        """
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.sender_email = sender_email
        self.sender_password = sender_password
    
    def send_discrepancy_alert(self, recipient_emails, discrepancies, extracted_data):
        """Send email alert about found discrepancies"""
        
        subject = f"⚠️ Form 2307 Discrepancy Alert - Cert #{extracted_data['fields'].get('Certificate_No', 'Unknown')}"
        
        # Build HTML email body
        html_content = f"""
        <html>
        <body style="font-family: Arial, sans-serif;">
            <h2 style="color: #d9534f;">Form 2307 Discrepancy Detected</h2>
            
            <h3>Document Information:</h3>
            <table style="border-collapse: collapse; width: 100%;">
                <tr>
                    <td style="padding: 8px; border: 1px solid #ddd;"><strong>Certificate No:</strong></td>
                    <td style="padding: 8px; border: 1px solid #ddd;">{extracted_data['fields'].get('Certificate_No', 'N/A')}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; border: 1px solid #ddd;"><strong>Company (Payor):</strong></td>
                    <td style="padding: 8px; border: 1px solid #ddd;">{extracted_data['fields'].get('Payor_Name', 'N/A')}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; border: 1px solid #ddd;"><strong>Client (Payee):</strong></td>
                    <td style="padding: 8px; border: 1px solid #ddd;">{extracted_data['fields'].get('Payee_Name', 'N/A')}</td>
                </tr>
            </table>
            
            <h3 style="color: #d9534f;">Discrepancies Found:</h3>
            <table style="border-collapse: collapse; width: 100%;">
                <tr style="background-color: #f2f2f2;">
                    <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Field</th>
                    <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">OCR Extracted</th>
                    <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Ledger Value</th>
                </tr>
        """
        
        for disc in discrepancies:
            html_content += f"""
                <tr>
                    <td style="padding: 8px; border: 1px solid #ddd;">{disc['field']}</td>
                    <td style="padding: 8px; border: 1px solid #ddd; background-color: #fff3cd;">{disc['extracted']}</td>
                    <td style="padding: 8px; border: 1px solid #ddd; background-color: #d4edda;">{disc['ledger']}</td>
                </tr>
            """
        
        html_content += """
            </table>
            
            <p style="margin-top: 20px;">
                <strong>Action Required:</strong> Please review and verify the correct values.
            </p>
            
            <p style="color: #666; font-size: 12px; margin-top: 30px;">
                This is an automated alert from the Form 2307 OCR System.
            </p>
        </body>
        </html>
        """
        
        try:
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = self.sender_email
            msg['To'] = ', '.join(recipient_emails)
            
            html_part = MIMEText(html_content, 'html')
            msg.attach(html_part)
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)
            
            print(f"✓ Email alert sent to {len(recipient_emails)} recipient(s)")
            return True
        
        except Exception as e:
            print(f"✗ Failed to send email: {e}")
            return False
    
    def send_batch_summary(self, recipient_emails, summary_stats):
        """Send summary email after batch processing"""
        
        subject = f"📊 Form 2307 Batch Processing Complete - {summary_stats['total_processed']} files"
        
        html_content = f"""
        <html>
        <body style="font-family: Arial, sans-serif;">
            <h2 style="color: #5cb85c;">Batch Processing Summary</h2>
            
            <table style="border-collapse: collapse; width: 100%; margin-top: 20px;">
                <tr>
                    <td style="padding: 12px; border: 1px solid #ddd; background-color: #f9f9f9;"><strong>Total Files Processed:</strong></td>
                    <td style="padding: 12px; border: 1px solid #ddd;">{summary_stats['total_processed']}</td>
                </tr>
                <tr>
                    <td style="padding: 12px; border: 1px solid #ddd; background-color: #f9f9f9;"><strong>Successful Extractions:</strong></td>
                    <td style="padding: 12px; border: 1px solid #ddd; color: #5cb85c;">{summary_stats['successful']}</td>
                </tr>
                <tr>
                    <td style="padding: 12px; border: 1px solid #ddd; background-color: #f9f9f9;"><strong>Matches Found:</strong></td>
                    <td style="padding: 12px; border: 1px solid #ddd; color: #5cb85c;">{summary_stats.get('matches', 0)}</td>
                </tr>
                <tr>
                    <td style="padding: 12px; border: 1px solid #ddd; background-color: #f9f9f9;"><strong>Discrepancies:</strong></td>
                    <td style="padding: 12px; border: 1px solid #ddd; color: #d9534f;">{summary_stats.get('discrepancies', 0)}</td>
                </tr>
                <tr>
                    <td style="padding: 12px; border: 1px solid #ddd; background-color: #f9f9f9;"><strong>New Entries:</strong></td>
                    <td style="padding: 12px; border: 1px solid #ddd; color: #0275d8;">{summary_stats.get('new_entries', 0)}</td>
                </tr>
                <tr>
                    <td style="padding: 12px; border: 1px solid #ddd; background-color: #f9f9f9;"><strong>Average Confidence:</strong></td>
                    <td style="padding: 12px; border: 1px solid #ddd;">{summary_stats.get('avg_confidence', 0):.1f}%</td>
                </tr>
            </table>
            
            <p style="margin-top: 20px;">
                Processing completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            </p>
            
            <p style="color: #666; font-size: 12px; margin-top: 30px;">
                Automated report from Form 2307 OCR System
            </p>
        </body>
        </html>
        """
        
        try:
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = self.sender_email
            msg['To'] = ', '.join(recipient_emails)
            
            html_part = MIMEText(html_content, 'html')
            msg.attach(html_part)
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)
            
            print(f"✓ Summary email sent")
            return True
        
        except Exception as e:
            print(f"✗ Failed to send summary: {e}")
            return False


# ============ INTEGRATED PROCESSOR ============

class IntegratedForm2307System:
    """Complete system with OCR + Google Sheets + Email alerts"""
    
    def __init__(self, google_creds_path, spreadsheet_id, 
                 smtp_server=None, smtp_port=None, 
                 sender_email=None, sender_password=None,
                 alert_recipients=None):
        
        self.ocr = Form2307OCRHybrid(use_easyocr=True)
        self.sheets = GoogleSheetsLedger(google_creds_path, spreadsheet_id)
        
        if all([smtp_server, smtp_port, sender_email, sender_password]):
            self.email = EmailAlerts(smtp_server, smtp_port, sender_email, sender_password)
            self.alert_recipients = alert_recipients or []
        else:
            self.email = None
            print("ℹ️  Email alerts disabled (no SMTP config)")
    
    def process_with_sync(self, file_path, filename, auto_update=False):
        """Process file and sync with Google Sheets"""
        
        print(f"\n{'='*60}")
        print(f"Processing: {filename}")
        print(f"{'='*60}")
        
        # Extract data
        result = self.ocr.process_image_file(file_path)
        fields = result['fields']
        
        print(f"✓ Extracted with {result['overall_conf']:.1f}% confidence")
        
        # Read current ledger
        ledger_df = self.sheets.read_ledger()
        
        # Compare with ledger
        comparison = self.ocr.compare_with_ledger(result, ledger_df)
        
        # Prepare data for sheets
        sheet_data = {
            'Certificate_No': fields.get('Certificate_No'),
            'Period_From': fields.get('Period_From'),
            'Period_To': fields.get('Period_To'),
            'Payor_TIN': fields.get('Payor_TIN'),
            'Payor_Name': fields.get('Payor_Name'),
            'Payee_TIN': fields.get('Payee_TIN'),
            'Payee_Name': fields.get('Payee_Name'),
            'ATC': fields.get('ATC'),
            'Amount_Total': fields.get('Amount_Total'),
            'Tax_Withheld': fields.get('Tax_Withheld'),
            'Status': comparison['status'],
            'Confidence': f"{result['overall_conf']:.1f}%",
            'Source_File': filename
        }
        
        # Handle different cases
        if comparison['status'] == 'new_entry':
            print("📝 New entry - adding to ledger")
            if auto_update:
                self.sheets.append_row(sheet_data)
        
        elif comparison['status'] == 'match':
            print("✓ Perfect match with ledger")
        
        elif comparison['status'] == 'mismatch':
            print(f"⚠️  {len(comparison['discrepancies'])} discrepanc(y/ies) found!")
            
            for disc in comparison['discrepancies']:
                print(f"  • {disc['field']}: OCR={disc['extracted']} vs Ledger={disc['ledger']}")
            
            # Find and highlight the row
            row_num = self.sheets.find_row_by_cert(fields.get('Certificate_No'))
            if row_num:
                self.sheets.highlight_discrepancy(row_num)
            
            # Send email alert
            if self.email and self.alert_recipients:
                self.email.send_discrepancy_alert(
                    self.alert_recipients,
                    comparison['discrepancies'],
                    result
                )
        
        return {
            'filename': filename,
            'result': result,
            'comparison': comparison,
            'sheet_data': sheet_data
        }
    
    def batch_process_with_sync(self, folder_path, auto_update=False):
        """Process entire folder with real-time sync"""
        
        results = []
        stats = {
            'total_processed': 0,
            'successful': 0,
            'matches': 0,
            'discrepancies': 0,
            'new_entries': 0,
            'errors': 0,
            'confidences': []
        }
        
        print("\n" + "="*60)
        print("BATCH PROCESSING WITH GOOGLE SHEETS SYNC")
        print("="*60)
        
        for root, dirs, files in os.walk(folder_path):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.pdf')):
                    stats['total_processed'] += 1
                    full_path = os.path.join(root, f)
                    
                    try:
                        if f.lower().endswith('.pdf'):
                            pages = self.ocr.pdf_to_images(full_path)
                            if pages:
                                res = self.process_with_sync(pages[0], f, auto_update)
                            else:
                                continue
                        else:
                            res = self.process_with_sync(full_path, f, auto_update)
                        
                        results.append(res)
                        stats['successful'] += 1
                        stats['confidences'].append(res['result']['overall_conf'])
                        
                        if res['comparison']['status'] == 'match':
                            stats['matches'] += 1
                        elif res['comparison']['status'] == 'mismatch':
                            stats['discrepancies'] += 1
                        elif res['comparison']['status'] == 'new_entry':
                            stats['new_entries'] += 1
                    
                    except Exception as e:
                        print(f"✗ Error with {f}: {e}")
                        stats['errors'] += 1
        
        # Calculate average confidence
        if stats['confidences']:
            stats['avg_confidence'] = np.mean(stats['confidences'])
        else:
            stats['avg_confidence'] = 0
        
        # Send summary email
        if self.email and self.alert_recipients:
            self.email.send_batch_summary(self.alert_recipients, stats)
        
        # Print final summary
        print("\n" + "="*60)
        print("PROCESSING COMPLETE")
        print("="*60)
        print(f"Total processed: {stats['total_processed']}")
        print(f"Successful: {stats['successful']}")
        print(f"Matches: {stats['matches']}")
        print(f"Discrepancies: {stats['discrepancies']}")
        print(f"New entries: {stats['new_entries']}")
        print(f"Errors: {stats['errors']}")
        print(f"Avg confidence: {stats['avg_confidence']:.1f}%")
        
        return results, stats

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


# ============ USAGE EXAMPLES ============

def example_basic_usage():
    """Example 1: Basic OCR without sync"""
    print("\n### EXAMPLE 1: Basic OCR Only ###\n")
    
    ocr = Form2307OCRHybrid(use_easyocr=True)
    result = ocr.process_image_file('/path/to/form2307.pdf')
    
    print("Extracted Fields:")
    for key, value in result['fields'].items():
        print(f"  {key}: {value}")


def example_with_google_sheets():
    """Example 2: OCR with Google Sheets sync"""
    print("\n### EXAMPLE 2: With Google Sheets ###\n")
    
    # Initialize
    system = IntegratedForm2307System(
        google_creds_path='/path/to/service-account.json',
        spreadsheet_id='your-spreadsheet-id-here'
    )
    
    # Process single file
    system.process_with_sync(
        file_path='/path/to/form2307.pdf',
        filename='form2307.pdf',
        auto_update=True  # Automatically add new entries
    )


def example_full_system():
    """Example 3: Complete system with email alerts"""
    print("\n### EXAMPLE 3: Full System with Alerts ###\n")
    
    system = IntegratedForm2307System(
        # Google Sheets
        google_creds_path='/content/service-account.json',
        spreadsheet_id='1AbC123XyZ456...',
        
        # Email alerts
        smtp_server='smtp.gmail.com',
        smtp_port=587,
        sender_email='your.email@gmail.com',
        sender_password='your-app-password',
        alert_recipients=['finance@company.com', 'data@company.com']
    )
    
    # Batch process with auto-sync
    results, stats = system.batch_process_with_sync(
        folder_path='/content/2307s/',
        auto_update=True
    )


def example_quick_test():
    """Example 4: Quick test without external dependencies"""
    print("\n### EXAMPLE 4: Quick Local Test ###\n")
    
    # Just OCR
    ocr = Form2307OCRHybrid(use_easyocr=True)
    
    # Process folder and save to CSV
    df = ocr.batch_process(
        folder='/content/2307s/',
        output_csv='results.csv'
    )
    
    print(f"\nProcessed {len(df)} files")
    print(df.head())


if __name__ == "__main__":
    # Show setup instructions
    setup_instructions()
    
    # Run quick test
    # example_quick_test()
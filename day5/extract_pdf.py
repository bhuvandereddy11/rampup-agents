import pdfplumber

with pdfplumber.open("court_document.pdf") as pdf:
    print(f"Number of pages: {len(pdf.pages)}")
    first_page_text = pdf.pages[0].extract_text()
    print("\n--- First page text ---\n")
    print(first_page_text)
import json

from dotenv import load_dotenv

from .graph import run_pipeline

SAMPLE_NDA_TEXT = """\
MUTUAL NON-DISCLOSURE AGREEMENT

This Mutual Non-Disclosure Agreement ("Agreement") is entered into as of January 15, 2024
(the "Effective Date") by and between Acme Corp, a Delaware corporation ("Acme"), and
John Doe, an individual ("Recipient").

1. PURPOSE. The parties wish to explore a potential business relationship and, in connection
with that opportunity, may disclose confidential technical and business information to one
another.

2. CONFIDENTIAL INFORMATION. "Confidential Information" means all technical and business
information disclosed by either party, whether orally or in writing, during the engagement.

3. TERM. This Agreement shall remain in effect for a period of two (2) years from the
Effective Date, unless earlier terminated as provided herein.

4. TERMINATION. Either party may terminate this Agreement at any time by providing thirty
(30) days written notice to the other party.

5. GOVERNING LAW. This Agreement shall be governed by and construed in accordance with the
laws of the State of Delaware, without regard to its conflict of laws principles.

IN WITNESS WHEREOF, the parties have executed this Agreement as of the Effective Date.
"""


if __name__ == "__main__":
    load_dotenv()

    result = run_pipeline(SAMPLE_NDA_TEXT)
    print(json.dumps(result, indent=2))

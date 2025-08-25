import pandas as pd
import fitz  

def parse_document_to_dataframe(pdf_path, threshold_font_size=None):
    # Initialize lists to store headings and body text
    headings = []
    bodies = []
    
    # Open the PDF document
    doc = fitz.open(pdf_path)
    
    # Variables to keep track of current heading and body text
    current_heading = None
    current_body_text = ""
    
    # Loop through each page in the document
    for page_num in range(doc.page_count):
        page = doc[page_num]
        blocks = page.get_text("dict")["blocks"]
        
        print(f"Processing page {page_num + 1}/{doc.page_count}...")  
        
        for block in blocks:
            if "lines" not in block:
                continue
            
            for line in block["lines"]:
                # Concatenate spans to form a complete line
                line_text = " ".join(span["text"].strip() for span in line["spans"])
                
                # Get the average font size of the line to check if it's a heading
                avg_font_size = sum(span["size"] for span in line["spans"]) / len(line["spans"])
                
                # If no threshold is set, initialize it with an average font size
                if threshold_font_size is None:
                    threshold_font_size = sum(
                        span["size"] for block in blocks for line in block.get("lines", []) for span in line["spans"]
                    ) / len([span["size"] for block in blocks for line in block.get("lines", []) for span in line["spans"]])
                    print(f"Threshold font size set to {threshold_font_size:.2f}")  # Debug: print threshold
                
                # Determine if the line is a heading or part of the body text
                if avg_font_size >= threshold_font_size and line_text.isupper():
                    # If there's an existing heading and body, save it before starting a new heading
                    if current_heading and current_body_text:
                        print(f"Detected heading: {current_heading}")  # Debug: print detected heading
                        headings.append(current_heading)
                        bodies.append(current_body_text.strip())
                    
                    # Start a new heading
                    current_heading = line_text
                    current_body_text = ""
                else:
                    # Accumulate body text
                    current_body_text += line_text + " "
        
        # Debug: check accumulated text after each page
        print(f"End of page {page_num + 1} - current heading: {current_heading}")
        print(f"Accumulated body text so far: {current_body_text[:200]}...")  # Print first 200 chars

    # After the loop, save any remaining heading and body text
    if current_heading and current_body_text:
        headings.append(current_heading)
        bodies.append(current_body_text.strip())
    
    # Close the document
    doc.close()
    
    # Create a DataFrame from the parsed headings and body texts
    df = pd.DataFrame({"Heading": headings, "Body": bodies})
    return df

# Use the function to parse a PDF document
pdf_path = "C:/Users/vivek/OneDrive/Desktop/DSIP/michigan.pdf"
df = parse_document_to_dataframe(pdf_path,14)

# Save the DataFrame to a CSV file
csv_output_path = "parsed_document_2.csv"  # Specify the desired output file path
df.to_csv(csv_output_path, index=False)

print(f"Data saved to {csv_output_path}")

import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
from docx import Document

# Download NLTK data for sentence tokenization
nltk.download('punkt')

# Load the CSV data
df = pd.read_csv('C:/Users/vivek/Downloads/parsed_document_2.csv')

# Initialize the VADER sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Function to classify sentiment and return score for sorting
def classify_sentiment_vader(text):
    score = analyzer.polarity_scores(text)
    return score['compound']

# Function to process the data and classify each sentence
def process_and_classify(df):
    # Initialize the columns with None (or empty list if you prefer) for each row
    df['positive_points'] = None
    df['negative_points'] = None
    df['positive_scores'] = None
    df['negative_scores'] = None

    # Iterate through each row
    for index, row in df.iterrows():
        heading = row['Heading']
        body_text = row['Body']
        
        # Split the body text into sentences (points)
        points = sent_tokenize(body_text)
        
        # Initialize lists to store positive and negative points along with their scores
        positive_points = []
        negative_points = []
        positive_scores = []
        negative_scores = []

        # Classify each point (sentence) as positive or negative
        for point in points:
            sentiment_score = classify_sentiment_vader(point)
            if sentiment_score >= 0.05:  # Positive sentiment
                positive_points.append(point)
                positive_scores.append(sentiment_score)
            elif sentiment_score <= -0.05:  # Negative sentiment
                negative_points.append(point)
                negative_scores.append(sentiment_score)
        
        # Assign the positive and negative points and scores back to the DataFrame
        df.at[index, 'positive_points'] = positive_points
        df.at[index, 'negative_points'] = negative_points
        df.at[index, 'positive_scores'] = positive_scores
        df.at[index, 'negative_scores'] = negative_scores
    
    return df

# Process the data
processed_df = process_and_classify(df)

# Function to get the top 3 ranked points
def get_top_3_points(points, scores):
    # Sort points based on sentiment score
    sorted_points = [x for _, x in sorted(zip(scores, points), reverse=True)]
    return sorted_points[:3]

# Function to create the Word document
def create_word_document(df):
    doc = Document()
    doc.add_heading('Sentiment Analysis Results', 0)

    # Iterate through each row to write the data to the Word document
    for index, row in df.iterrows():
        heading = row['Heading']
        positive_points = row['positive_points']
        negative_points = row['negative_points']
        positive_scores = row['positive_scores']
        negative_scores = row['negative_scores']

        # Add heading for the section
        doc.add_heading(heading, level=1)

        # Add top 3 positive points
        doc.add_heading('Top 3 Positive Statements', level=2)
        top_positive_points = get_top_3_points(positive_points, positive_scores)
        for point in top_positive_points:
            doc.add_paragraph(f'- {point}')

        # Add top 3 negative points
        doc.add_heading('Top 3 Negative Statements', level=2)
        top_negative_points = get_top_3_points(negative_points, negative_scores)
        for point in top_negative_points:
            doc.add_paragraph(f'- {point}')

        # Add a page break after each section
        doc.add_page_break()

    # Save the document
    doc.save('sentiment_analysis_report.docx')

# Generate the Word document
create_word_document(processed_df)

# Optionally, save the classified points to CSV for reference
processed_df.to_csv('classified_points.csv', index=False)


import matplotlib.pyplot as plt

# Create a dictionary to store counts for each heading
heading_sentiment_counts = {}

# Iterate through each row and classify sentences by heading
for index, row in df.iterrows():
    heading = row['Heading']
    positive_count = len(row['positive_points'])
    negative_count = len(row['negative_points'])
    
    if heading not in heading_sentiment_counts:
        heading_sentiment_counts[heading] = {'positive': 0, 'negative': 0}
    
    heading_sentiment_counts[heading]['positive'] += positive_count
    heading_sentiment_counts[heading]['negative'] += negative_count

# Convert the dictionary into a DataFrame for easy plotting
sentiment_data = []
for heading, counts in heading_sentiment_counts.items():
    sentiment_data.append({
        'heading': heading,
        'positive': counts['positive'],
        'negative': counts['negative']
    })

sentiment_df = pd.DataFrame(sentiment_data)

# Plot the sentiment counts by heading
sentiment_df.set_index('heading', inplace=True)
sentiment_df.plot(kind='bar', stacked=True, figsize=(10, 6), color=['#66b3ff', '#ff6666'])
plt.title('Sentiment Breakdown by Heading')
plt.xlabel('Heading')
plt.ylabel('Number of Sentences')
plt.xticks(rotation=45, ha='right')
plt.legend(title='Sentiment', loc='upper right')
plt.tight_layout()
plt.show()



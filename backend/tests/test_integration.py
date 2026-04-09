import os
import sys
from pathlib import Path

from news_analyst.agent.fetcher import fetch_articles

def main():
    # Verify env vars are set
    required_keys = ["NEWSAPI_KEY", "GROQ_API_KEY"]
    missing = [key for key in required_keys if not os.environ.get(key)]
    
    
    print(" Environment variables found")
    print("\nFetching articles for topic: 'artificial intelligence'")
    print("-" * 60)
    
    try:
        articles = fetch_articles("artificial intelligence")
        
        print(f"\nSuccess! Fetched {len(articles)} articles\n")
        
        for i, article in enumerate(articles, 1):
            print(f"{i}. {article.title}")
            print(f"   Source: {article.source}")
            print(f"   URL: {article.url}")
            print(f"   Published: {article.published_at}")
            print(f"   Topic: {article.topic}")
            print(f"   Embeddable text preview: {article.embeddable_text[:100]}...")
            print()
    
    except Exception as e:
        print(f" Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

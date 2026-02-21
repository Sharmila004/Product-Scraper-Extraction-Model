import argparse
import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options

def accept_cookies(driver):
    """Try to click common cookie consent buttons."""
    keywords = ["accept", "agree", "got it", "allow"]
    buttons = driver.find_elements(By.XPATH, "//button | //a")
    for btn in buttons:
        try:
            text = btn.text.strip().lower()
            if any(k in text for k in keywords):
                btn.click()
                time.sleep(1)
                break
        except:
            continue

def extract_visible_text(driver):
    """Remove scripts/styles and return visible text from <body>."""
    driver.execute_script("""
        for (let tag of ['script', 'style', 'noscript']) {
            document.querySelectorAll(tag).forEach(e => e.remove());
        }
    """)
    body = driver.find_element(By.TAG_NAME, "body")
    return body.text.strip()

def main():
    parser = argparse.ArgumentParser(description="Simple page text scraper")
    parser.add_argument("--url", required=True, help="Target URL to scrape")
    parser.add_argument("--output", help="Optional output file to save text")
    args = parser.parse_args()

    # Setup headless Chrome
    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1920,1080")

    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(60)

    try:
        driver.get(args.url)
        time.sleep(2)
        accept_cookies(driver)
        time.sleep(1)
        text = extract_visible_text(driver)
        print(text)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(text)
    finally:
        driver.quit()

if __name__ == "__main__":
    main()
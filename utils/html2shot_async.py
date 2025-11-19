"""
HTML file screenshot tool - asynchronous version
Directly loads HTML files and automatically handles all relative path resources
"""

import asyncio
import os
import time
import io
import traceback
from pathlib import Path
from typing import Optional, List, Dict
from PIL import Image
from playwright.async_api import async_playwright, Page, Browser, BrowserContext
from utils.log import logger

async def all_images_loaded(page: Page, timeout: float = 3.0) -> bool:
    """
    Check if all images on the page have finished loading
    
    :param page: Playwright's Page object
    :param timeout: Timeout in seconds
    :return: Whether all images have finished loading
    """
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            all_loaded = await page.evaluate('''
                () => {
                    const images = document.querySelectorAll('img');
                    if (images.length === 0) return true;
                    
                    return Array.from(images).every(img => {
                        if (!img.complete) return false;
                        if (img.naturalWidth === 0 && img.src) return false;
                        return true;
                    });
                }
            ''')
            
            if all_loaded:
                return True
                
            await asyncio.sleep(0.1)  # Wait 100ms and retry
            
        except Exception as e:
            logger.error(f"Error checking image load status: {e}")
            await asyncio.sleep(0.1)
    
    logger.debug(f"Warning: Images loading timeout after {timeout} seconds")
    return False


async def wait_for_fonts_loaded(page: Page, timeout: float = 2.0) -> bool:
    """
    Wait for fonts to finish loading
    
    :param page: Playwright's Page object
    :param timeout: Timeout in seconds
    :return: Whether fonts have finished loading
    """
    try:
        await page.wait_for_function(
            'document.fonts.ready',
            timeout=timeout * 1000
        )
        return True
    except:
        return False


async def html2shot(
    html_file_path: str,
    output_file: Optional[str] = None,
    headless: bool = True,
    wait_time: float = 0.5,
    viewport: Optional[dict] = None,
    use_viewport: bool = False
) -> Image.Image:
    """
    Convert an HTML file to a screenshot
    
    :param html_file_path: Path to the HTML file
    :param output_file: Output PNG file path (optional, if not provided, only returns an Image object)
    :param headless: Whether to use headless mode (default True)
    :param wait_time: Extra wait time to ensure rendering is complete (default 0.5 seconds)
    :param viewport: Custom viewport size (optional)
    :param use_viewport: Whether to restrict the viewport (default False, let the page expand naturally)
    :return: PIL Image object
    """
    
    # Check if the file exists
    if not os.path.exists(html_file_path):
        raise FileNotFoundError(f"HTML file not found: {html_file_path}")
    
    # Convert to absolute path
    html_file_path = os.path.abspath(html_file_path)
    
    # Build file URL
    if os.name == 'nt':  # Windows
        file_url = 'file:///' + html_file_path.replace('\\', '/')
    else:  # Unix/Linux/Mac
        file_url = 'file://' + html_file_path
    
    async with async_playwright() as p:
        # Launch browser
        launch_args = ['--disable-blink-features=AutomationControlled']
        if not use_viewport:
            launch_args.extend(['--window-size=1920,1080'])
        
        browser = await p.chromium.launch(
            headless=headless,
            args=launch_args
        )
        
        context = None
        page = None
        
        try:
            # Create context
            context_options = {}
            if use_viewport:
                context_options['viewport'] = viewport or {'width': 1920, 'height': 1080}
            
            context = await browser.new_context(**context_options)
            page = await context.new_page()
            
            # --- Start of modification ---
            # Load HTML file
            # For local files, 'load' or 'domcontentloaded' is more reliable than 'networkidle'.
            # 'load' waits for all resources (images, CSS) to finish loading.
            await page.goto(file_url, wait_until='load', timeout=60000)
            
            # Remove redundant waits, as page.goto already handles it
            # await page.wait_for_load_state('domcontentloaded')
            # await page.wait_for_load_state('networkidle')
            
            # Keep more precise checks for font and image loading
            await wait_for_fonts_loaded(page, timeout=2.0)
            await all_images_loaded(page, timeout=5.0)
            # --- End of modification ---
            
            # Extra wait to ensure rendering is complete
            if wait_time > 0:
                await asyncio.sleep(wait_time)
            
            # Take screenshot
            screenshot_bytes = await page.screenshot(
                full_page=True,
                animations="disabled",
                timeout=60000
            )
            
            # Convert to PIL Image
            image = Image.open(io.BytesIO(screenshot_bytes))
            
            # Save file (if output path is specified)
            if isinstance(output_file, Path):
                output_file = str(output_file)
            if output_file:
                # Ensure output directory exists
                output_dir = os.path.dirname(output_file)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                
                # Ensure it's a PNG format
                if not output_file.lower().endswith('.png'):
                    output_file = output_file + '.png'
                
                # Save as PNG
                image.save(output_file, format='PNG', optimize=True)
            
            return image
            
        except Exception as e:
            logger.error(f"Error during screenshot: {e}")
            traceback.print_exc()
            
            # Return a blank image as a fallback
            image = Image.new('RGB', (1920, 1080), color='white')
            if output_file:
                if output_dir := os.path.dirname(output_file):
                    os.makedirs(output_dir, exist_ok=True)
                image.save(output_file, format='PNG')
            return image
            
        finally:
            # Clean up resources
            if page:
                await page.close()
            if context:
                await context.close()
            await browser.close()


async def batch_html_to_screenshots(
    html_files: List[str],
    output_dir: str = "screenshots",
    headless: bool = True,
    wait_time: float = 0.5
) -> Dict[str, Image.Image]:
    """
    Batch process multiple HTML files
    
    :param html_files: List of HTML file paths
    :param output_dir: Output directory
    :param headless: Whether to use headless mode
    :param wait_time: Extra wait time for each page
    :return: A dictionary mapping file paths to Image objects
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # Share a browser instance for efficiency
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=headless,
            args=['--disable-blink-features=AutomationControlled', '--window-size=1920,1080']
        )
        
        try:
            for html_file in html_files:
                context = None
                page = None
                
                try:
                    # Generate output filename
                    base_name = Path(html_file).stem
                    output_file = os.path.join(output_dir, f"{base_name}.png")
                    
                    
                    # Create context and page
                    context = await browser.new_context()
                    page = await context.new_page()
                    
                    # Load file
                    file_path = os.path.abspath(html_file)
                    if os.name == 'nt':
                        file_url = 'file:///' + file_path.replace('\\', '/')
                    else:
                        file_url = 'file://' + file_path
                    
                    await page.goto(file_url, wait_until='networkidle', timeout=60000)
                    await page.wait_for_load_state('networkidle')
                    await wait_for_fonts_loaded(page, timeout=2.0)
                    await all_images_loaded(page, timeout=5.0)
                    
                    if wait_time > 0:
                        await asyncio.sleep(wait_time)
                    
                    # Take screenshot
                    screenshot_bytes = await page.screenshot(
                        full_page=True,
                        animations="disabled",
                        timeout=60000
                    )
                    
                    image = Image.open(io.BytesIO(screenshot_bytes))
                    image.save(output_file, format='PNG', optimize=True)
                    
                    results[html_file] = image
                    
                except Exception as e:
                    logger.error(f"✗ Failed to take screenshot of {html_file}: {e}")
                    results[html_file] = None
                    
                finally:
                    # Clean up resources for the current page
                    if page:
                        await page.close()
                    if context:
                        await context.close()
                    
        finally:
            await browser.close()
    
    return results



def quick_shot(html_file: str, output_name: str = None) -> Image.Image:
    """
    Synchronous quick screenshot function
    """
    return asyncio.run(html2shot(html_file, output_name))




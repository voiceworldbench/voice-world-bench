import asyncio
from pyppeteer import launch

async def main():
    browser = await launch(headless=True, args=['--no-sandbox'])
    page = await browser.newPage()
    await page.goto('http://localhost:8001/')
    await page.waitForSelector('#hero-banner-el', {'visible': True})
    
    metrics = await page.evaluate('''() => {
        const hb = document.getElementById('hero-banner-el');
        const hc = document.getElementById('hero-content-el');
        const h2 = hc.querySelector('h2');
        return {
            hb_height: hb.offsetHeight,
            hc_height: hc.offsetHeight,
            h2_visible: h2 ? h2.offsetHeight > 0 : false,
            h2_text: h2 ? h2.innerText : null,
            html: hc.innerHTML.slice(0, 200)
        };
    }''')
    print(metrics)
    await browser.close()

asyncio.get_event_loop().run_until_complete(main())

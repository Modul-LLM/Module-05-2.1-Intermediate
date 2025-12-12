import scrapy


class ProvHTMLScraper(scrapy.Spider):
    name = "prov_html_scraper"
    allowed_domains = ["wikipedia.org"]
    start_urls = ["https://id.wikipedia.org/wiki/Provinsi_di_Indonesia"]

    async def parse(self, response):
        province_urls = response.css(
            "table > tbody#mwRA >tr > td > b > a::attr(href)"
        ).getall()
        for url in province_urls:
            yield response.follow(url, callback=self.get_province_html)

    async def get_province_html(self, response):
        yield {"url": response.url, "html": response.text}

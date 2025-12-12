import scrapy


class UrlPrintScraper(scrapy.Spider):
    name = "print_url"
    allowed_domains = ["wikipedia.org"]
    start_urls = ["https://id.wikipedia.org/wiki/Provinsi_di_Indonesia"]

    async def parse(self, response):
        province_urls = response.css(
            "table > tbody#mwRA >tr > td > b > a::attr(href)"
        ).getall()
        for url in province_urls:
            print(url)

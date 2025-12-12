import scrapy


class IndoProvScraper(scrapy.Spider):
    name = "provindo"
    allowed_domains = ["wikipedia.org"]
    start_urls = ["https://id.wikipedia.org/wiki/Provinsi_di_Indonesia"]

    async def parse(self, response):
        province_urls = response.css(
            "table > tbody#mwRA >tr > td > b > a::attr(href)"
        ).getall()
        for url in province_urls:
            yield response.follow(url, callback=self.parse_province)

    async def parse_province(self, response):
        yield {
            "url": response.url,
            "body": response.css("#bodyContent").get()
        }

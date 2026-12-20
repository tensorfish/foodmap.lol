# IndexNow — foodmap.lol

Key: `f6f3d793a666497298b0f2e557307954` (served at `https://foodmap.lol/f6f3d793a666497298b0f2e557307954.txt`).

Ping after every deploy that changes `/`, `/study/`, `/connect/`, `/cuisine/` or the sitemap:

```bash
curl -s -X POST "https://api.indexnow.org/IndexNow" -H 'Content-Type: application/json' \
  -d '{
    "host": "foodmap.lol",
    "key": "f6f3d793a666497298b0f2e557307954",
    "keyLocation": "https://foodmap.lol/f6f3d793a666497298b0f2e557307954.txt",
    "urlList": [
      "https://foodmap.lol/",
      "https://foodmap.lol/study/",
      "https://foodmap.lol/connect/",
      "https://foodmap.lol/cuisine/",
      "https://foodmap.lol/sitemap.xml"
    ]
  }'
# Expect HTTP 200 or 202.
```

Consumers: Bing, Yandex, Naver, Seznam. Google does not consume IndexNow — use Search Console for Google.

# REST API Design Guidelines

## Versioning and Pagination

Public REST APIs use URI versioning such as /v1/orders. Collection endpoints default to 50 items per page with a hard maximum of 200.

## Rate Limiting

Default API rate limit is 1000 requests per minute per API key.

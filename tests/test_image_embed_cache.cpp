#include "image_embed_cache.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at line %d\n", __LINE__); \
    std::exit(1); } } while (false)

int main() {
    using sparkcu::image_cache_limit;
    CHECK(image_cache_limit(nullptr) == 0);
    CHECK(image_cache_limit("") == 0);
    CHECK(image_cache_limit("0") == 0);
    CHECK(image_cache_limit("2") == 2 * 1024 * 1024);
    CHECK(image_cache_limit("-1") == 0);
    CHECK(image_cache_limit("7MiB") == 0);
    CHECK(image_cache_limit("18446744073709551615") == 0);

    using Cache = sparkcu::ImageEmbedCache<int>;
    const std::string a = "data:image/png;base64,QQ==";
    const std::string b = "data:image/png;base64,Qg==";
    const std::string c = "data:image/png;base64,Qw==";
    Cache disabled(0);
    disabled.insert(a, std::make_shared<int>(1), 1024);
    CHECK(!disabled.find(a) && disabled.bytes() == 0 && disabled.misses() == 0);
    Cache cache(3000);
    cache.insert("https://example.invalid/a", std::make_shared<int>(1), 1024);
    CHECK(!cache.find("https://example.invalid/a") && cache.bytes() == 0);
    cache.insert(a, std::make_shared<int>(1), 3000);
    CHECK(cache.bytes() == 0);
    cache.insert(a, std::make_shared<int>(1), 1024);
    CHECK(cache.bytes() > 1024 && cache.bytes() < 1500);
    CHECK(!cache.find(b));
    CHECK(!cache.find("data:image/jpeg;base64,QQ=="));
    cache.insert(b, std::make_shared<int>(2), 1024);
    CHECK(*cache.find(a) == 1);
    CHECK(cache.hits() == 1 && cache.misses() == 2);
    cache.insert(c, std::make_shared<int>(3), 1024);
    CHECK(!cache.find(b));
    auto active_a = cache.find(a);
    auto active_c = cache.find(c);
    CHECK(active_a && active_c && cache.bytes() <= 3000);
    const size_t charged = cache.bytes();
    cache.insert(b, std::make_shared<int>(2), 1024);
    CHECK(!cache.find(b) && charged == cache.bytes());
    active_c.reset();
    cache.insert(b, std::make_shared<int>(2), 1024);
    CHECK(!cache.find(c) && *cache.find(b) == 2 && cache.find(a) == active_a);
    CHECK(cache.bytes() <= 3000);
    std::puts("Image embedding cache checks passed");
}

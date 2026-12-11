from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
from typing import Annotated, Literal
from urllib.parse import quote, unquote, urljoin, urlsplit

from pydantic import AwareDatetime, BaseModel, Field, StringConstraints

from backend.integrations.base import CatalogError
from backend.integrations.dulcemartina.client import DulceMartinaClient, origin
from backend.schemas.catalog import CatalogProduct, CatalogVariant, OfferReference, VariantAvailability


ExternalId = Annotated[str, StringConstraints(pattern=r"^[0-9]+$")]
Slug = Annotated[str, StringConstraints(pattern=r"^[^/\\?#\s]+$")]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonNegative = Annotated[int, Field(strict=True, ge=0)]


class PublishedProduct(BaseModel):
    id: ExternalId
    slug: Slug
    update_at: AwareDatetime


class ProductList(BaseModel):
    productos: list[PublishedProduct]


class Category(BaseModel):
    nombre: NonEmpty


class Image(BaseModel):
    url: NonEmpty


class Size(BaseModel):
    id: ExternalId
    talle: NonEmpty
    stock: NonNegative


class Color(BaseModel):
    nombre_color: NonEmpty
    imagenes: list[Image]
    talles: list[Size]


class ProductDetail(BaseModel):
    id: ExternalId
    nombre: NonEmpty
    slug: Slug
    descripcion: str | None
    precio: NonNegative
    genero: Literal["HOMBRE", "MUJER", "AMBOS"]
    categoria: Category
    subcategoria: Category
    variantes: list[Color]


class ProductResponse(BaseModel):
    producto: ProductDetail


class DulceMartinaAdapter:
    def __init__(self, client: DulceMartinaClient, public_url: str):
        self.client = client
        self.public_url = origin(public_url)

    def _detail(self, slug: str, external_product_id: str) -> ProductDetail:
        product = self.client.get(f"/api/products/{quote(slug, safe='')}", ProductResponse).producto
        if product.id != external_product_id or product.slug != slug:
            raise CatalogError("DulceMartina devolvió un producto distinto al solicitado.")
        return product

    def _image_url(self, url: str) -> str:
        url = urljoin(f"{self.public_url}/", url)
        parsed = urlsplit(url)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
            raise CatalogError("DulceMartina devolvió una URL de imagen inválida.")
        return url

    def _normalize(self, product: ProductDetail, summary: PublishedProduct) -> CatalogProduct:
        images: dict[str, None] = {}
        variants = []
        for color in product.variantes:
            color_images = [self._image_url(image.url) for image in color.imagenes]
            images.update(dict.fromkeys(color_images))
            for size in color.talles:
                variants.append(CatalogVariant(
                    external_variant_id=size.id, attributes={"color": color.nombre_color, "talle": size.talle},
                    image_url=color_images[0] if color_images else None,
                    price=Decimal(product.precio), stock=size.stock, stock_managed=True, available=size.stock > 0,
                ))
        return CatalogProduct(
            external_product_id=product.id, name=product.nombre, description=product.descripcion,
            categories=list(dict.fromkeys([product.categoria.nombre, product.subcategoria.nombre])),
            attributes={"género": {"HOMBRE": "Hombre", "MUJER": "Mujer", "AMBOS": "Unisex"}[product.genero]},
            images=list(images), product_url=f"{self.public_url}/producto/{quote(product.slug, safe='')}",
            external_updated_at=summary.update_at, variants=variants,
        )

    def fetch_catalog(self) -> list[CatalogProduct]:
        published = self.client.get("/api/products", ProductList).productos
        return [self._normalize(self._detail(product.slug, product.id), product) for product in published]

    def fetch_availability(self, offers: Sequence[OfferReference]) -> dict[str, VariantAvailability]:
        by_product: dict[tuple[str, str], set[str]] = defaultdict(set)
        for offer in offers:
            path = urlsplit(offer.product_url or "").path
            if path.startswith("/producto/") and path.removeprefix("/producto/"):
                slug = unquote(path.removeprefix("/producto/"))
                by_product[offer.external_product_id, slug].add(offer.external_variant_id)

        quotes = {}
        for (external_id, slug), variant_ids in by_product.items():
            try:
                product = self._detail(slug, external_id)
            except CatalogError:
                continue
            for color in product.variantes:
                for size in color.talles:
                    if size.id in variant_ids:
                        quotes[size.id] = VariantAvailability(
                            price=Decimal(product.precio), currency="ARS", available=size.stock > 0, stock=size.stock,
                        )
        return quotes

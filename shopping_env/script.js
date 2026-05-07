lucide.createIcons();

// Custom Alert UI Override
window.alert = function (message) {
  const alertModal = document.getElementById('alert-modal');
  document.getElementById('alert-message').textContent = message;

  // Add contextual icon styling based on text semantics
  const iconContainer = document.getElementById('alert-icon');
  const msgLower = (message || '').toString().toLowerCase();

  if (msgLower.includes('error') || msgLower.includes('empty') || msgLower.includes('invalid') || msgLower.includes('must be logged in') || msgLower.includes('please') || msgLower.includes('not match') || msgLower.includes('already exists') || msgLower.includes('no saved')) {
    iconContainer.style.color = 'var(--danger)';
    iconContainer.innerHTML = '<i data-lucide="alert-circle" size="48"></i>';
  } else if (msgLower.includes('success')) {
    iconContainer.style.color = 'var(--success)';
    iconContainer.innerHTML = '<i data-lucide="check-circle-2" size="48"></i>';
  } else {
    iconContainer.style.color = 'var(--accent)';
    iconContainer.innerHTML = '<i data-lucide="info" size="48"></i>';
  }

  lucide.createIcons({ root: iconContainer });
  alertModal.style.display = 'flex';
};

document.getElementById('close-alert-btn').addEventListener('click', () => {
  document.getElementById('alert-modal').style.display = 'none';
});

document.getElementById('alert-modal').addEventListener('click', (e) => {
  if (e.target.id === 'alert-modal') document.getElementById('alert-modal').style.display = 'none';
});

let products = [];

let cart = [];
let wishlist = [];
let userProfile = null;
let userOrders = [];

function formatCurrency(value) {
  return `$${Number(value || 0).toFixed(2)}`;
}

function getCartItemsPayload() {
  return cart.map(item => ({ product_id: item.id, quantity: item.quantity }));
}

function getCartTotal() {
  return cart.reduce((acc, curr) => acc + (curr.price * curr.quantity), 0);
}

function maskCardNumber(cardNumber) {
  if (!cardNumber) return 'No Saved Card';
  const last4 = cardNumber.slice(-4);
  return `**** **** **** ${last4}`;
}

function updateWishlistUI() {
  document.getElementById('wishlist-count').textContent = wishlist.length;
}

window.toggleWishlist = function (id) {
  if (wishlist.includes(id)) {
    wishlist = wishlist.filter(itemId => itemId !== id);
  } else {
    wishlist.push(id);
  }
  updateWishlistUI();
  // Trigger re-render to reflect new heart states
  if (typeof applyFilters === 'function') {
    applyFilters();
  } else {
    renderProducts();
  }
};

function renderProducts(items = products) {
  const grid = document.getElementById('product-grid');
  grid.innerHTML = '';

  if (items.length === 0) {
    grid.innerHTML = '<div style="grid-column: 1/-1; padding: 40px; text-align: center; color: var(--text-muted);">No products found in this category.</div>';
    return;
  }

  items.forEach(p => {
    const div = document.createElement('div');
    div.className = 'product-card';
    div.onclick = () => openProductModal(p.id);
    const isSoldOut = (p.inventory || 0) <= 0;
    div.innerHTML = `
            <div class="product-image" style="background-image: url('${p.image}'); background-size: cover; background-position: center; ${isSoldOut ? 'filter: grayscale(1); opacity: 0.7;' : ''}">
                ${p.image ? '' : '<i data-lucide="image"></i>'}
                ${isSoldOut ? '<div style="position:absolute; top:12px; left:12px; background:rgba(15,23,42,0.84); color:white; padding:6px 10px; border-radius:999px; font-size:11px; font-weight:700; letter-spacing:0.04em; text-transform:uppercase;">Sold Out</div>' : ''}
                <div class="wishlist-btn" onclick="event.stopPropagation(); toggleWishlist(${p.id})">
                    <i data-lucide="heart" size="16"${wishlist.includes(p.id) ? ' fill="#ef4444" color="#ef4444"' : ''}></i>
                </div>
            </div>
            <div class="product-details" style="${isSoldOut ? 'opacity: 0.72;' : ''}">
                <div style="display:flex; justify-content:space-between; gap:8px; align-items:center; margin-bottom:8px;">
                    <div style="font-size:12px; font-weight:700; letter-spacing:0.04em; text-transform:uppercase; color:var(--text-muted);">${p.brand || p.category}</div>
                    <div style="font-size:11px; color:var(--success); background:rgba(16,185,129,0.12); padding:4px 8px; border-radius:999px;">${p.fulfillment || `Ships in ${p.shipping_days || 3}d`}</div>
                </div>
                <div class="product-title">${p.name}</div>
                <div style="font-size:13px; color:var(--text-muted); margin-bottom:10px; display:-webkit-box; -webkit-line-clamp:2; line-clamp:2; -webkit-box-orient:vertical; overflow:hidden;">${p.description || ''}</div>
                <div class="product-rating">
                    <i data-lucide="star" fill="currentColor" size="14"></i>
                    <span>${p.rating}</span>
                    <span class="count clickable-reviews" onclick="event.stopPropagation(); openReviewsModal(${p.id})">(${p.reviews} reviews)</span>
                </div>
                <div class="product-price-row">
                    <div class="price">$${p.price.toFixed(2)}</div>
                    <button class="add-btn" onclick="event.stopPropagation(); addToCart(${p.id})" ${isSoldOut ? 'disabled style="opacity:0.45; cursor:not-allowed;"' : ''}>
                        <i data-lucide="plus" size="18"></i>
                    </button>
                </div>
            </div>
        `;
    grid.appendChild(div);
  });
  lucide.createIcons({ root: grid });
}

function updateCartUI() {
  const cartCount = document.getElementById('cart-count');
  const items = cart.reduce((acc, curr) => acc + curr.quantity, 0);
  cartCount.textContent = items;

  const cartItemsContainer = document.getElementById('cart-items');
  const cartTotalPrice = document.getElementById('cart-total-price');

  if (cart.length === 0) {
    cartItemsContainer.innerHTML = '<div class="empty-cart">Your cart is empty</div>';
    cartTotalPrice.textContent = '$0.00';
  } else {
    let total = 0;
    cartItemsContainer.innerHTML = '';
    cart.forEach(item => {
      total += item.price * item.quantity;
      const div = document.createElement('div');
      div.className = 'cart-item';
      div.style.cssText = 'display: flex; gap: 12px; margin-bottom: 16px; align-items: center; border-bottom: 1px solid var(--border-color); padding-bottom: 16px;';
      div.innerHTML = `
              <img src="${item.image}" alt="${item.name}" style="width: 60px; height: 60px; object-fit: cover; border-radius: 8px;">
              <div style="flex: 1;">
                 <div style="font-size: 14px; font-weight: 500;">${item.name}</div>
                 <div style="color: var(--accent); font-weight: bold; margin-top: 4px;">$${item.price.toFixed(2)}</div>
                 <div style="font-size: 12px; color: var(--text-muted); margin-top: 4px;">${item.fulfillment === 'Store Pickup' ? `Pickup: ${item.pickup_address || 'Store location shown at checkout'}` : `Ship in ${item.shipping_days || 3} day(s)`}</div>
              </div>
              <div style="display: flex; align-items: center; gap: 8px;">
                 <span style="font-size: 14px; background: var(--bg-tertiary); padding: 2px 8px; border-radius: 4px;">x${item.quantity}</span>
                 <i data-lucide="trash-2" style="cursor: pointer; color: var(--danger); width: 16px;" onclick="removeFromCart(${item.id})"></i>
              </div>
          `;
      cartItemsContainer.appendChild(div);
    });
    lucide.createIcons({ root: cartItemsContainer });
    cartTotalPrice.textContent = `$${total.toFixed(2)}`;
  }
}

window.addToCart = function (id) {
  const product = products.find(p => p.id === id);
  if (!product) return;
  if ((product.inventory || 0) <= 0) {
    alert('This item is currently out of stock.');
    return;
  }
  const existing = cart.find(c => c.id === id);
  if (existing) {
    if (existing.quantity >= (product.inventory || 0)) {
      alert(`Only ${product.inventory} unit(s) are available for ${product.name}.`);
      return;
    }
    existing.quantity += 1;
  } else {
    cart.push({ ...product, quantity: 1 });
  }
  updateCartUI();
};

window.removeFromCart = function (id) {
  cart = cart.filter(c => c.id !== id);
  updateCartUI();
};

// Cart Modal Logic
const cartModal = document.getElementById('cart-modal');
const cartBtn = document.getElementById('cart-btn');
const closeCartBtn = document.getElementById('close-cart');

cartBtn.addEventListener('click', () => {
  cartModal.style.display = 'flex';
});

closeCartBtn.addEventListener('click', () => {
  cartModal.style.display = 'none';
});

cartModal.addEventListener('click', (e) => {
  if (e.target === cartModal) cartModal.style.display = 'none';
});

// Category and Search Filtering
const searchInput = document.getElementById('search-input');
const categoriesNav = document.getElementById('categories-nav');
const wishlistNavBtn = document.getElementById('wishlist-btn-nav');
const brandFilter = document.getElementById('filter-brand');
const colorFilter = document.getElementById('filter-color');
const sizeFilter = document.getElementById('filter-size');
const storageFilter = document.getElementById('filter-storage');
const fulfillmentFilter = document.getElementById('filter-fulfillment');
const sortFilter = document.getElementById('filter-sort');
const attributeFilters = [
  { element: brandFilter, field: 'brand', label: 'All Brands' },
  { element: colorFilter, field: 'color', label: 'All Colors' },
  { element: sizeFilter, field: 'size', label: 'All Sizes' },
  { element: storageFilter, field: 'storage', label: 'All Storage' },
  { element: fulfillmentFilter, field: 'fulfillment', label: 'Any Fulfillment' },
];
let activeCategory = 'All';

function renderCategoryTabs() {
  const categories = ['All', ...new Set(products.map(p => p.category).filter(Boolean).sort())];
  categoriesNav.innerHTML = categories.map(category => `
    <div
      class="category${category === activeCategory ? ' active' : ''}"
      data-category="${category}"
      style="height: 42px; min-width: 72px; padding: 0 10px; box-sizing: border-box; ${category === activeCategory ? 'background: rgba(37, 99, 235, 0.14); color: #0f172a; border: 1px solid rgba(37, 99, 235, 0.28); box-shadow: inset 0 0 0 1px rgba(37, 99, 235, 0.05);' : 'background: transparent; color: var(--text-muted); border: 1px solid transparent; box-shadow: none;'}"
    >${category}</div>
  `).join('');
}

function populateFilterSelect(selectEl, values, label) {
  if (!selectEl) return;
  const current = selectEl.value;
  selectEl.innerHTML = `<option value="">${label}</option>`;
  values.filter(Boolean).sort().forEach(value => {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = value;
    if (value === current) option.selected = true;
    selectEl.appendChild(option);
  });
}

function hasNonNullValueForEveryProduct(field) {
  return products.length > 0 && products.every(product => {
    const value = product?.[field];
    return value !== null && value !== undefined && `${value}`.trim() !== '';
  });
}

function syncAttributeFilterVisibility() {
  attributeFilters.forEach(({ element, field }) => {
    if (!element) return;
    const shouldShow = hasNonNullValueForEveryProduct(field);
    if (!shouldShow) {
      element.value = '';
    }
    element.style.display = shouldShow ? '' : 'none';
  });
}

function getProductsForActiveCategoryContext() {
  if (activeCategory === 'Wishlist') {
    return products.filter(product => wishlist.includes(product.id));
  }
  if (activeCategory === 'All') {
    return products;
  }
  return products.filter(product => product.category === activeCategory);
}

function syncBrandFilterOptions() {
  const categoryProducts = getProductsForActiveCategoryContext();
  const availableBrands = [...new Set(categoryProducts.map(product => product.brand).filter(Boolean))];
  populateFilterSelect(brandFilter, availableBrands, 'All Brands');
  if (brandFilter.value && !availableBrands.includes(brandFilter.value)) {
    brandFilter.value = '';
  }
}

function hydrateCatalogFilters() {
  renderCategoryTabs();
  attributeFilters.forEach(({ element, field, label }) => {
    populateFilterSelect(element, [...new Set(products.map(product => product[field]))], label);
  });
  syncAttributeFilterVisibility();
  syncBrandFilterOptions();
}

function applyFilters() {
  syncBrandFilterOptions();
  const q = searchInput.value.toLowerCase();
  const filtered = products.filter(p => {
    let matchCategory = true;
    if (activeCategory === 'Wishlist') {
      matchCategory = wishlist.includes(p.id);
    } else if (activeCategory !== 'All') {
      matchCategory = p.category === activeCategory;
    }
    const matchBrand = !brandFilter.value || p.brand === brandFilter.value;
    const matchColor = !colorFilter.value || p.color === colorFilter.value;
    const matchSize = !sizeFilter.value || p.size === sizeFilter.value;
    const matchStorage = !storageFilter.value || p.storage === storageFilter.value;
    const matchFulfillment = !fulfillmentFilter.value || p.fulfillment === fulfillmentFilter.value;
    const tags = Array.isArray(p.tags) ? p.tags.join(' ').toLowerCase() : '';
    const features = Array.isArray(p.features) ? p.features.join(' ').toLowerCase() : '';
    const matchSearch = p.name.toLowerCase().includes(q)
      || p.category.toLowerCase().includes(q)
      || (p.brand || '').toLowerCase().includes(q)
      || (p.description || '').toLowerCase().includes(q)
      || tags.includes(q)
      || features.includes(q);
    return matchCategory && matchBrand && matchColor && matchSize && matchStorage && matchFulfillment && matchSearch;
  });
  const sorted = [...filtered];
  if (sortFilter.value === 'price_asc') {
    sorted.sort((a, b) => a.price - b.price || b.rating - a.rating);
  } else if (sortFilter.value === 'price_desc') {
    sorted.sort((a, b) => b.price - a.price || b.rating - a.rating);
  } else if (sortFilter.value === 'rating') {
    sorted.sort((a, b) => b.rating - a.rating || b.reviews - a.reviews);
  } else if (sortFilter.value === 'reviews') {
    sorted.sort((a, b) => b.reviews - a.reviews || b.rating - a.rating);
  }
  renderProducts(sorted);
  updateHeroAd(sorted);
}

function updateHeroAd(filteredProducts) {
  const heroBanner = document.getElementById('hero-banner-el');
  const heroContent = document.getElementById('hero-content-el');
  const heroProductImage = document.getElementById('hero-product-image');

  if (!heroBanner || !heroContent || !heroProductImage) return;

  if (!filteredProducts || filteredProducts.length === 0) {
    heroBanner.style.display = 'none';
    return;
  }

  const featured = [...filteredProducts].sort((a, b) => b.rating - a.rating)[0];

  heroProductImage.src = featured.image || '';
  heroProductImage.alt = featured.name;
  heroBanner.style.display = 'flex';

  heroContent.innerHTML = `
    <div class="hero-kicker">Featured Deals</div>
    <h2 class="hero-title" style="text-shadow: 0 4px 12px rgba(0,0,0,0.3);">${featured.name}</h2>
    <p class="hero-copy">${featured.description || (featured.review_texts && featured.review_texts[0]) || 'Incredible product, highly rated by our customers.'}</p>
    <div class="hero-meta">
      <div class="hero-meta-chip">$${featured.price.toFixed(2)}</div>
      <div class="hero-meta-chip">${featured.brand || featured.category}</div>
      <div class="hero-meta-chip">${featured.rating} stars</div>
      <div class="hero-meta-chip">${featured.reviews} reviews</div>
    </div>
    <div class="hero-actions">
      <button class="primary-btn" onclick="openProductModal(${featured.id})" style="background: white; color: black; border: none; padding: 12px 22px; font-size: 15px; font-weight: 600; box-shadow: 0 4px 12px rgba(0,0,0,0.2);">View Options & Buy</button>
    </div>
  `;
}

searchInput.addEventListener('input', applyFilters);
[...attributeFilters.map(({ element }) => element), sortFilter].forEach(el => {
  el.addEventListener('change', applyFilters);
});

categoriesNav.addEventListener('click', (event) => {
  const tab = event.target.closest('.category');
  if (!tab) return;
  activeCategory = tab.dataset.category || tab.textContent;
  renderCategoryTabs();
  applyFilters();
});

wishlistNavBtn.addEventListener('click', () => {
  activeCategory = 'Wishlist';
  renderCategoryTabs();
  applyFilters();
});

async function refreshProducts() {
  products = await window.DB.getProducts({ limit: 2000 });
  hydrateCatalogFilters();
  applyFilters();
}

function renderOrderHistory() {
  const ordersList = document.getElementById('profile-orders-list');
  const ordersEmpty = document.getElementById('profile-orders-empty');
  if (!ordersList || !ordersEmpty) return;
  if (!userOrders.length) {
    ordersList.innerHTML = '';
    ordersEmpty.style.display = 'block';
    return;
  }
  ordersEmpty.style.display = 'none';
  ordersList.innerHTML = userOrders.map(order => `
    <div style="border: 1px solid var(--border-color); border-radius: 12px; padding: 12px; background: white;">
      <div style="display:flex; justify-content:space-between; gap:8px; align-items:center; margin-bottom:8px;">
        <div style="font-size:13px; font-weight:700;">Order #${order.id}</div>
        <div style="font-size:12px; color: var(--text-muted);">${order.status}</div>
      </div>
      <div style="font-size:12px; color: var(--text-muted); margin-bottom:8px;">${formatCurrency(order.total_amount)} · ${order.created_at || ''}</div>
      <div style="display:flex; flex-direction:column; gap:8px;">
        ${order.items.map(item => `
          <div style="border-top: 1px solid var(--border-color); padding-top: 8px;">
            <div style="font-size:13px; font-weight:600;">${item.product_name}</div>
            <div style="font-size:12px; color: var(--text-muted); margin-top: 4px;">
              Qty ${item.quantity} · Refundable ${item.refundable_quantity} · ${item.fulfillment || 'Standard'}
            </div>
            <div style="font-size:12px; color: var(--text-muted); margin-top: 4px;">
              ${item.fulfillment === 'Store Pickup' ? `Pickup: ${item.pickup_address || 'Store pickup'}` : `Ship to: ${item.shipping_address || order.shipping_address || 'No address'}`}
            </div>
            ${item.refundable_quantity > 0 ? `<button class="primary-btn" onclick="refundOrderItemFromProfile(${item.id}, ${item.refundable_quantity})" style="margin-top:8px; width:100%; font-size:12px; padding:8px;">Refund ${item.refundable_quantity} item(s)</button>` : '<div style="font-size:12px; color: var(--text-muted); margin-top: 8px;">No refundable quantity remaining.</div>'}
          </div>
        `).join('')}
      </div>
    </div>
  `).join('');
}

function renderProfileState() {
  const currentUser = DB.getCurrentUser();
  document.getElementById('profile-username').textContent = currentUser?.username || 'User';
  document.getElementById('profile-shipping-address').textContent = userProfile?.shipping_address || 'No saved shipping address';
  document.getElementById('bind-profile-address').value = userProfile?.shipping_address || '';
  const paymentCard = userProfile?.payment_card;
  document.getElementById('profile-card').textContent = maskCardNumber(paymentCard?.card_number || '');
  document.getElementById('profile-card-balance').textContent = formatCurrency(paymentCard?.balance || 0);
  renderOrderHistory();
}

async function refreshUserState({ includeOrders = true } = {}) {
  const currentUser = DB.getCurrentUser();
  if (!currentUser) {
    userProfile = null;
    userOrders = [];
    return;
  }
  userProfile = await window.DB.getProfile(currentUser.username);
  if (includeOrders) {
    const ordersPayload = await window.DB.getOrders(currentUser.username);
    userOrders = ordersPayload.orders || [];
  }
  renderProfileState();
}

function renderCheckoutState() {
  const paymentCard = userProfile?.payment_card;
  const total = getCartTotal();
  document.getElementById('checkout-final-total').textContent = formatCurrency(total);
  document.getElementById('checkout-address').value = userProfile?.shipping_address || '';
  document.getElementById('checkout-card').value = paymentCard?.card_number || '';
  document.getElementById('checkout-cvv').value = '';
  document.getElementById('checkout-card-balance').textContent = formatCurrency(paymentCard?.balance || 0);
  document.getElementById('checkout-balance').value = '';
  const shippedItems = cart.filter(item => item.fulfillment !== 'Store Pickup');
  const pickupItems = cart.filter(item => item.fulfillment === 'Store Pickup');
  const summaryBits = [];
  if (shippedItems.length) {
    summaryBits.push(`${shippedItems.length} shipped item(s) use the shipping address above.`);
  }
  if (pickupItems.length) {
    summaryBits.push(...pickupItems.map(item => `${item.name}: pickup at ${item.pickup_address || 'GStore pickup location'}`));
  }
  document.getElementById('checkout-fulfillment-summary').textContent = summaryBits.join(' ');
}

window.refundOrderItemFromProfile = async function (orderItemId, quantity) {
  const currentUser = DB.getCurrentUser();
  if (!currentUser) {
    alert('Please log in to request a refund.');
    return;
  }
  try {
    await window.DB.refundOrderItem(currentUser.username, orderItemId, quantity, 'Customer requested refund');
    alert('Refund completed successfully.');
    await refreshUserState({ includeOrders: true });
    await refreshProducts();
  } catch (err) {
    alert(`Refund failed: ${err}`);
  }
};

// Checkout Logic
const checkoutBtn = document.getElementById('checkout-btn');
const checkoutProcessModal = document.getElementById('checkout-process-modal');
const closeCheckoutProcessBtn = document.getElementById('close-checkout-process');
const confirmOrderBtn = document.getElementById('confirm-order-btn');

checkoutBtn.addEventListener('click', async () => {
  if (cart.length === 0) {
    alert('Your cart is already empty!');
    return;
  }
  const user = DB.getCurrentUser();
  if (!user) {
    alert('You must be logged in to securely checkout using the database.');
    document.getElementById('cart-modal').style.display = 'none';
    document.getElementById('auth-modal').style.display = 'flex';
    return;
  }

  // Open real checkout modal
  document.getElementById('cart-modal').style.display = 'none';
  try {
    await refreshUserState({ includeOrders: false });
    renderCheckoutState();
  } catch (err) {
    alert(`Could not load saved checkout data: ${err}`);
    return;
  }
  checkoutProcessModal.style.display = 'flex';
});

document.getElementById('checkout-bind-btn').addEventListener('click', async () => {
  const card = document.getElementById('checkout-card').value.trim();
  const cvv = document.getElementById('checkout-cvv').value.trim();
  const balance = document.getElementById('checkout-balance').value.trim();
  if (!card || !cvv) return alert('Please input card and cvv to bind');

  const btn = document.getElementById('checkout-bind-btn');
  btn.textContent = 'Binding...';
  try {
    const user = DB.getCurrentUser();
    await window.DB.bindCard(user.username, card, cvv, balance || null);
    await refreshUserState({ includeOrders: false });
    renderCheckoutState();
    alert('Card bound successfully to your account!');
  } catch (err) {
    alert(err);
  } finally {
    btn.textContent = 'Bind Card';
  }
});

closeCheckoutProcessBtn.addEventListener('click', () => {
  checkoutProcessModal.style.display = 'none';
});

confirmOrderBtn.addEventListener('click', async () => {
  const user = DB.getCurrentUser();
  const address = document.getElementById('checkout-address').value.trim();
  const card = document.getElementById('checkout-card').value.trim();
  const cvv = document.getElementById('checkout-cvv').value.trim();

  if (!card || !cvv) {
    alert('Please fill out all payment fields.');
    return;
  }

  confirmOrderBtn.innerHTML = '<i data-lucide="loader-2" class="spin"></i> Placing order...';
  lucide.createIcons({ root: confirmOrderBtn }); // Re-render lucide icons for the new content
  try {
    const payload = await window.DB.placeOrder(user.username, card, cvv, address, getCartItemsPayload());
    alert(`Order #${payload.order_id} placed successfully. Remaining balance: ${formatCurrency(payload.remaining_balance)}`);
    cart = [];
    updateCartUI();
    checkoutProcessModal.style.display = 'none';
    await refreshUserState({ includeOrders: true });
    await refreshProducts();

    if (typeof addAgentMessage === 'function') {
      addAgentMessage(`Order #${payload.order_id} completed for ${user.username}. Inventory and payment balance were updated in the shopping database.`);
      scrollToBottom();
    }
  } catch (err) {
    alert(`Checkout Error: ${err}`);
  } finally {
    confirmOrderBtn.innerHTML = '<i data-lucide="lock" size="16" style="margin-right: 8px;"></i> Pay and Place Order';
    lucide.createIcons({ root: confirmOrderBtn });
  }
});

/* Chat & Voice Agent Logic */
const voiceButton = document.getElementById('voice-button');
const toggleMicBtn = document.getElementById('toggle-mic');
const visualizer = document.getElementById('visualizer');
const chatHistory = document.getElementById('chat-history');
const botStatusDot = document.querySelector('.status-dot');
const statusText = document.getElementById('status-text');
const agentInput = document.getElementById('agent-input');
const sendButton = document.getElementById('send-button');
const clearChatBtn = document.getElementById('clear-chat-btn');
const mainContent = document.querySelector('.main-content');
const assistantDivider = document.getElementById('assistant-divider');
const agentPanel = document.querySelector('.agent-panel');
const assistantAgentTypeSelect = document.getElementById('assistant-agent-type');
const assistantModelSelect = document.getElementById('assistant-model-select');
const assistantModelCustomInput = document.getElementById('assistant-model-custom');

let isRecording = false;
let assistantConfig = null;

let isResizingAssistant = false;

assistantDivider.addEventListener('mousedown', (event) => {
  isResizingAssistant = true;
  document.body.style.userSelect = 'none';
  event.preventDefault();
});

window.addEventListener('mousemove', (event) => {
  if (!isResizingAssistant) return;
  const viewportWidth = window.innerWidth;
  const desiredWidth = viewportWidth - event.clientX;
  const nextWidth = Math.max(300, Math.min(720, desiredWidth));
  document.documentElement.style.setProperty('--panel-width', `${nextWidth}px`);
  agentPanel.style.width = `${nextWidth}px`;
});

window.addEventListener('mouseup', () => {
  if (!isResizingAssistant) return;
  isResizingAssistant = false;
  document.body.style.userSelect = '';
});


const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
if (SpeechRecognition) {
  recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = false;

  recognition.onresult = (event) => {
    let transcript = '';
    for (let i = event.resultIndex; i < event.results.length; ++i) {
      transcript += event.results[i][0].transcript;
    }
    const finalTranscript = transcript.trim();
    if (finalTranscript) {
      addUserMessage(finalTranscript);
      processAgentLogic(finalTranscript);
    }
  };
}

function scrollToBottom() {
  chatHistory.scrollTop = chatHistory.scrollHeight;
}

let currentSessionId = "web-session-" + Math.random().toString(36).substring(2, 15);

function escapeHtml(value) {
  return (value ?? '').toString().replace(/[&<>"']/g, (char) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  }[char]));
}

function formatMessageHtml(value) {
  return escapeHtml(value).replace(/\n/g, '<br>');
}

function getSelectedAgentType() {
  return assistantAgentTypeSelect.value || assistantConfig?.default_agent_type || 'core';
}

function getSelectedModel() {
  const customModel = assistantModelCustomInput.value.trim();
  return customModel || assistantModelSelect.value || '';
}

function updateAssistantStatus(text, isProcessing = false) {
  statusText.textContent = text;
  botStatusDot.classList.toggle('processing', isProcessing);
}

function populateAgentTypes() {
  if (!assistantConfig) return;
  assistantAgentTypeSelect.innerHTML = assistantConfig.agent_types.map((option) => `
    <option value="${escapeHtml(option.id)}">${escapeHtml(option.label)}</option>
  `).join('');
  assistantAgentTypeSelect.value = assistantConfig.default_agent_type || assistantConfig.agent_types[0]?.id || 'core';
}

function populateModelOptions() {
  if (!assistantConfig) return;
  const agentType = getSelectedAgentType();
  const models = assistantConfig.model_options?.[agentType] || [];
  const preferredModel = assistantModelCustomInput.value.trim()
    || assistantModelSelect.dataset.selectedModel
    || models[0]
    || '';

  assistantModelSelect.innerHTML = models.map((model) => `
    <option value="${escapeHtml(model)}">${escapeHtml(model)}</option>
  `).join('');

  if (models.includes(preferredModel)) {
    assistantModelSelect.value = preferredModel;
  } else if (models.length > 0) {
    assistantModelSelect.value = models[0];
  }

  assistantModelSelect.dataset.selectedModel = assistantModelSelect.value || '';
}

async function initAssistantConfig() {
  try {
    const response = await fetch('/api/assistant/config');
    if (!response.ok) {
      throw new Error(`Server responded with ${response.status}`);
    }
    const payload = await response.json();
    assistantConfig = payload.assistant;
    populateAgentTypes();
    populateModelOptions();
    const selectedModel = getSelectedModel() || assistantConfig.agent_types[0]?.default_model || '';
    updateAssistantStatus(`Connected to ${getSelectedAgentType()} · ${selectedModel}`);
  } catch (error) {
    console.error('Failed to load assistant config', error);
    updateAssistantStatus('Assistant config unavailable');
  }
}

async function processAgentLogic(text) {
  const selectedAgentType = getSelectedAgentType();
  const selectedModel = getSelectedModel();
  const currentUser = window.DB.getCurrentUser();
  updateAssistantStatus(`Processing with ${selectedAgentType} · ${selectedModel || 'default model'}...`, true);

  try {
    const response = await fetch('/api/assistant/chat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        session_id: currentSessionId,
        user_id: currentUser?.username || 'web-ui',
        message: text,
        agent_type: selectedAgentType,
        model: selectedModel
      })
    });

    if (!response.ok) {
      const errorPayload = await response.json().catch(() => ({}));
      throw new Error(errorPayload.error || `Server responded with ${response.status}`);
    }

    const payload = await response.json();
    if (payload.message) addAgentMessage(payload.message);
    (payload.products || []).forEach(showActionCard);
    assistantModelSelect.dataset.selectedModel = payload.model || selectedModel;
    updateAssistantStatus(`Connected to ${payload.agent_type || selectedAgentType} · ${payload.model || selectedModel || 'default model'}`);
  } catch (e) {
    console.error(e);
    addAgentMessage(`Sorry, I encountered an error communicating with the AI agent backend. ${e.message}`);
    updateAssistantStatus('Assistant backend unavailable');
  } finally {
    botStatusDot.classList.remove('processing');
  }
}

function showActionCard(product) {
  const div = document.createElement('div');
  div.className = 'agent-action-card';
  // Instead of lucide image, let's use the product image if available
  div.innerHTML = `
        <div class="agent-action-img" style="background-image: url('${product.image}'); background-size: cover; background-position: center; border: none;">
            ${product.image ? '' : '<i data-lucide="image"></i>'}
        </div>
        <div class="agent-action-details">
            <div class="agent-action-title">${escapeHtml(product.name)}</div>
            <div class="agent-action-price">$${product.price.toFixed(2)}</div>
        </div>
        <button class="agent-action-btn" onclick="addToCart(${product.id}); this.textContent='Added!';">Add to Cart</button>
    `;
  chatHistory.appendChild(div);
  lucide.createIcons({ root: div });
  scrollToBottom();
}

function addAgentMessage(text) {
  const div = document.createElement('div');
  div.className = 'message agent-message';
  div.innerHTML = `
        <div class="message-avatar"><i data-lucide="bot"></i></div>
        <div class="message-content">${formatMessageHtml(text)}</div>
    `;
  chatHistory.appendChild(div);
  lucide.createIcons({ root: div });
  scrollToBottom();
}

function addUserMessage(text) {
  const div = document.createElement('div');
  div.className = 'message user-message';
  div.innerHTML = `
        <div class="message-avatar"><i data-lucide="user"></i></div>
        <div class="message-content">${formatMessageHtml(text)}</div>
    `;
  chatHistory.appendChild(div);
  lucide.createIcons({ root: div });
  scrollToBottom();
}

function toggleRecording() {
  isRecording = !isRecording;

  if (isRecording) {
    voiceButton.classList.add('recording');
    toggleMicBtn.style.color = 'var(--danger)';
    visualizer.classList.remove('inactive');
    voiceButton.querySelector('.voice-status').textContent = 'Listening...';

    // Add a temporary user message
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user-message temp-recording';
    messageDiv.innerHTML = `
            <div class="message-avatar"><i data-lucide="user"></i></div>
            <div class="message-content"><em>Recording audio...</em></div>
        `;
    chatHistory.appendChild(messageDiv);
    lucide.createIcons({ root: messageDiv });
    scrollToBottom();
    if (recognition) recognition.start();
  } else {
    voiceButton.classList.remove('recording');
    toggleMicBtn.style.color = '';
    visualizer.classList.add('inactive');
    voiceButton.querySelector('.voice-status').textContent = 'Hold to speak';

    const tempMsg = document.querySelector('.temp-recording');
    if (tempMsg) tempMsg.remove();

    if (recognition) {
      recognition.stop();
    } else {
      console.warn("Speech Recognition not supported in this browser.");
    }
  }
}

// Event Listeners
voiceButton.addEventListener('mousedown', toggleRecording);
voiceButton.addEventListener('mouseup', toggleRecording);
toggleMicBtn.addEventListener('click', () => {
  toggleRecording();
  setTimeout(() => toggleRecording(), 2000); // simulate listening duration
});

sendButton.addEventListener('click', () => {
  const text = agentInput.value.trim();
  if (text) {
    addUserMessage(text);
    agentInput.value = '';
    processAgentLogic(text);
  }
});

agentInput.addEventListener('keypress', (e) => {
  if (e.key === 'Enter') sendButton.click();
});

clearChatBtn.addEventListener('click', () => {
  currentSessionId = "web-session-" + Math.random().toString(36).substring(2, 15);
  chatHistory.innerHTML = `
    <div class="message system-message">
      Voice environment initialized. I can help you find products, compare prices, or add items to your cart.
    </div>
    <div class="message agent-message">
      <div class="message-avatar"><i data-lucide="bot"></i></div>
      <div class="message-content">
        Welcome to GStore! I'm your AI shopping assistant. Are you looking for anything specific today?
      </div>
    </div>
  `;
  lucide.createIcons({ root: chatHistory });
});

assistantAgentTypeSelect.addEventListener('change', () => {
  assistantModelCustomInput.value = '';
  assistantModelSelect.dataset.selectedModel = '';
  populateModelOptions();
  updateAssistantStatus(`Connected to ${getSelectedAgentType()} · ${getSelectedModel() || 'default model'}`);
});

assistantModelSelect.addEventListener('change', () => {
  assistantModelCustomInput.value = '';
  assistantModelSelect.dataset.selectedModel = assistantModelSelect.value;
  updateAssistantStatus(`Connected to ${getSelectedAgentType()} · ${getSelectedModel() || 'default model'}`);
});

assistantModelCustomInput.addEventListener('input', () => {
  updateAssistantStatus(`Connected to ${getSelectedAgentType()} · ${getSelectedModel() || 'default model'}`);
});

// Product Page Logic
const productPageSection = document.getElementById('product-page-section');
const productsSection = document.getElementById('products-section');
const heroBanner = document.getElementById('hero-banner-el');
const backToProductsBtn = document.getElementById('back-to-products-btn');
const reviewsPageSection = document.getElementById('reviews-page-section');
const backToProductBtn = document.getElementById('back-to-product-btn');
const reviewsLoadMoreBtn = document.getElementById('reviews-load-more-btn');
let currentProductId = null;
let currentReviewPage = 1;

window.openProductModal = function (id) {
  const product = products.find(p => p.id === id);
  if (!product) return;
  currentProductId = id;

  document.getElementById('page-product-image').style.backgroundImage = `url('${product.image}')`;
  document.getElementById('page-product-image').style.backgroundSize = 'cover';
  document.getElementById('page-product-image').style.backgroundPosition = 'center';
  if (product.image) {
    document.getElementById('page-product-image').innerHTML = '';
  }

  document.getElementById('page-product-category').textContent = product.category;
  document.getElementById('page-product-title').textContent = product.name;
  document.getElementById('page-product-rating').innerHTML = `
        <i data-lucide="star" fill="currentColor" size="16"></i>
        <span>${product.rating}</span>
        <span class="count clickable-reviews" style="cursor: pointer; text-decoration: underline; margin-left: 8px;" onclick="openReviewsModal(${product.id})">(${product.reviews} reviews)</span>
  `;
  document.getElementById('page-product-price').textContent = `$${product.price.toFixed(2)}`;
  document.getElementById('page-product-desc').textContent = product.description || 'No product description available.';
  document.getElementById('page-product-meta').innerHTML = `
        <div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">${product.brand || product.category}</div>
        <div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">${product.inventory > 0 ? `${product.inventory} in stock` : 'Out of stock'}</div>
        <div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">Delivery in ${product.shipping_days || 3} day(s)</div>
        ${product.color ? `<div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">Color: ${product.color}</div>` : ''}
        ${product.size ? `<div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">Size: ${product.size}</div>` : ''}
        ${product.storage ? `<div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">Storage: ${product.storage}</div>` : ''}
        ${product.fulfillment ? `<div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">${product.fulfillment}</div>` : ''}
        ${product.pickup_address ? `<div style="padding: 8px 12px; border-radius: 999px; background: var(--bg-tertiary);">Pickup: ${product.pickup_address}</div>` : ''}
  `;
  document.getElementById('page-product-features').innerHTML = (product.features || []).map(feature => `
        <div style="border: 1px solid var(--border-color); border-radius: 12px; padding: 12px 14px; background: white; font-size: 14px; color: var(--text-main);">
          ${feature}
        </div>
  `).join('');

  const addToCartBtn = document.getElementById('page-add-to-cart');
  const buyNowBtn = document.getElementById('page-buy-now');
  const disablePurchase = (product.inventory || 0) <= 0;
  addToCartBtn.disabled = disablePurchase;
  buyNowBtn.disabled = disablePurchase;
  addToCartBtn.style.opacity = disablePurchase ? '0.45' : '1';
  buyNowBtn.style.opacity = disablePurchase ? '0.45' : '1';
  addToCartBtn.style.cursor = disablePurchase ? 'not-allowed' : 'pointer';
  buyNowBtn.style.cursor = disablePurchase ? 'not-allowed' : 'pointer';

  addToCartBtn.onclick = () => {
    if (disablePurchase) return;
    addToCart(product.id);
    cartModal.style.display = 'flex';
  };

  buyNowBtn.onclick = () => {
    if (disablePurchase) return;
    addToCart(product.id);
    cartModal.style.display = 'flex';
  };

  lucide.createIcons({ root: productPageSection });

  reviewsPageSection.style.display = 'none';
  heroBanner.style.display = 'none';
  productsSection.style.display = 'none';
  productPageSection.style.display = 'block';

  const shoppingArea = document.querySelector('.shopping-area');
  if (shoppingArea) {
    shoppingArea.scrollTop = 0;
  } else {
    window.scrollTo(0, 0);
  }
};

backToProductsBtn.addEventListener('click', () => {
  reviewsPageSection.style.display = 'none';
  productPageSection.style.display = 'none';
  productsSection.style.display = 'block';
  applyFilters(); // This will restore the hero banner correctly if there are featured products
});

backToProductBtn.addEventListener('click', () => {
  reviewsPageSection.style.display = 'none';
  productPageSection.style.display = 'block';
});

// User Auth & Profiles Integration
const userBtn = document.getElementById('user-btn');
const authModal = document.getElementById('auth-modal');
const profileModal = document.getElementById('profile-modal');
const userStatusDot = document.getElementById('user-status-dot');

let isLoginMode = true;

function checkAuthState() {
  const user = DB.getCurrentUser();
  if (user) {
    userStatusDot.style.display = 'block';
  } else {
    userStatusDot.style.display = 'none';
    userProfile = null;
    userOrders = [];
  }
}

userBtn.addEventListener('click', async () => {
  const user = DB.getCurrentUser();
  if (user) {
    try {
      await refreshUserState({ includeOrders: true });
    } catch (err) {
      alert(`Could not load your account: ${err}`);
      return;
    }
    document.getElementById('profile-bind-form').style.display = 'none';
    document.getElementById('profile-shipping-form').style.display = 'none';
    profileModal.style.display = 'flex';
  } else {
    authModal.style.display = 'flex';
  }
});

document.getElementById('show-shipping-form').addEventListener('click', () => {
  const form = document.getElementById('profile-shipping-form');
  form.style.display = form.style.display === 'none' ? 'block' : 'none';
});

document.getElementById('show-bind-form').addEventListener('click', () => {
  const form = document.getElementById('profile-bind-form');
  form.style.display = form.style.display === 'none' ? 'block' : 'none';
});

document.getElementById('profile-address-btn').addEventListener('click', async () => {
  const user = DB.getCurrentUser();
  const address = document.getElementById('bind-profile-address').value.trim();
  const btn = document.getElementById('profile-address-btn');
  btn.textContent = 'Saving...';
  try {
    await window.DB.saveShippingAddress(user.username, address);
    await refreshUserState({ includeOrders: true });
    document.getElementById('profile-shipping-form').style.display = 'none';
    alert('Shipping address saved');
  } catch (err) {
    alert(err);
  } finally {
    btn.textContent = 'Save Shipping Address';
  }
});

document.getElementById('profile-bind-btn').addEventListener('click', async () => {
  const card = document.getElementById('bind-profile-card').value.trim();
  const cvv = document.getElementById('bind-profile-cvv').value.trim();
  const balance = document.getElementById('bind-profile-balance').value.trim();
  if (!card || !cvv) return alert('Please input card and cvv');

  const btn = document.getElementById('profile-bind-btn');
  btn.textContent = 'Saving...';
  try {
    const user = DB.getCurrentUser();
    await window.DB.bindCard(user.username, card, cvv, balance || null);
    await refreshUserState({ includeOrders: true });
    alert('Card bound successfully');
    document.getElementById('profile-bind-form').style.display = 'none';
  } catch (err) {
    alert(err);
  } finally {
    btn.textContent = 'Save New Card';
  }
});

document.getElementById('close-auth').addEventListener('click', () => authModal.style.display = 'none');
document.getElementById('close-profile').addEventListener('click', () => profileModal.style.display = 'none');

document.getElementById('auth-toggle').addEventListener('click', () => {
  isLoginMode = !isLoginMode;
  if (isLoginMode) {
    document.getElementById('auth-title').textContent = 'Sign In';
    document.getElementById('auth-submit-btn').textContent = 'Login';
    document.getElementById('auth-toggle').textContent = "Don't have an account? Sign up";
  } else {
    document.getElementById('auth-title').textContent = 'Sign Up';
    document.getElementById('auth-submit-btn').textContent = 'Register';
    document.getElementById('auth-toggle').textContent = "Already have an account? Log in";
  }
});

document.getElementById('auth-submit-btn').addEventListener('click', async () => {
  const username = document.getElementById('auth-username').value.trim();
  const pass = document.getElementById('auth-password').value.trim();

  if (!username || !pass) return alert("Please fill in username and password.");

  const btn = document.getElementById('auth-submit-btn');
  btn.textContent = 'Processing...';

  try {
    if (isLoginMode) {
      await window.DB.login(username, pass);
    } else {
      await window.DB.register(username, pass);
    }
    authModal.style.display = 'none';
    document.getElementById('auth-username').value = '';
    document.getElementById('auth-password').value = '';
    checkAuthState();
    await refreshUserState({ includeOrders: true });
  } catch (err) {
    alert(err);
  } finally {
    btn.textContent = isLoginMode ? 'Login' : 'Register';
  }
});

document.getElementById('logout-btn').addEventListener('click', () => {
  window.DB.logout();
  profileModal.style.display = 'none';
  checkAuthState();
  addAgentMessage('You logged out. Your cart data currently remains tied to your browser session.');
  scrollToBottom();
});

// Global modal background clicks
[checkoutProcessModal, authModal, profileModal].forEach(m => {
  m.addEventListener('click', (e) => {
    if (e.target === m) m.style.display = 'none';
  });
});

// Init
checkAuthState();
async function initStore() {
  try {
    await refreshProducts();
    if (DB.getCurrentUser()) {
      await refreshUserState({ includeOrders: true });
    }
  } catch (err) {
    console.error("Failed to load products from DB", err);
  }
}
initAssistantConfig();
initStore();

async function loadReviewsPage(id, page = 1) {
  return await window.DB.getProductReviews(id, { page, limit: 12 });
}

function renderReviewCard(review) {
  return `
    <article style="background:white; border:1px solid var(--border-color); border-radius:16px; padding:20px;">
      <div style="display:flex; justify-content:space-between; gap:12px; align-items:flex-start; margin-bottom:10px;">
        <div>
          <div style="font-weight:700; margin-bottom:4px;">${review.title}</div>
          <div style="font-size:13px; color:var(--text-muted);">${review.author}${review.verified ? ' · Verified purchase' : ''}</div>
        </div>
        <div style="font-size:12px; color:var(--text-muted);">${review.days_ago} days ago</div>
      </div>
      <div style="display:flex; align-items:center; gap:2px; color: var(--warning); margin-bottom:12px;">
        ${Array.from({ length: 5 }).map((_, idx) => `<i data-lucide="star" size="14" ${idx < review.rating ? 'fill="currentColor"' : ''}></i>`).join('')}
      </div>
      <p style="line-height:1.6; color:var(--text-main); margin-bottom:12px;">${review.text}</p>
      <div style="font-size:12px; color:var(--text-muted);">${review.helpful_count} shoppers found this helpful</div>
    </article>
  `;
}

window.openReviewsModal = async function (id) {
  const product = products.find(p => p.id === id);
  if (!product) return;
  currentProductId = id;
  currentReviewPage = 1;
  document.getElementById('reviews-page-title').textContent = `${product.name} Reviews`;
  document.getElementById('reviews-page-subtitle').innerHTML = `
    <div style="display:flex; align-items:center; gap:6px;">
      <i data-lucide="star" fill="currentColor" size="14" style="color: var(--warning)"></i>
      <span>${product.rating}</span>
      <span>${product.reviews} synthesized customer reviews</span>
    </div>
  `;
  const response = await loadReviewsPage(id, currentReviewPage);
  const list = document.getElementById('reviews-page-list');
  list.innerHTML = response.reviews.map(renderReviewCard).join('');
  reviewsLoadMoreBtn.style.display = response.has_more ? 'inline-flex' : 'none';
  heroBanner.style.display = 'none';
  productsSection.style.display = 'none';
  productPageSection.style.display = 'none';
  reviewsPageSection.style.display = 'block';
  lucide.createIcons({ root: reviewsPageSection });
};

reviewsLoadMoreBtn.addEventListener('click', async () => {
  if (!currentProductId) return;
  currentReviewPage += 1;
  const response = await loadReviewsPage(currentProductId, currentReviewPage);
  const list = document.getElementById('reviews-page-list');
  list.insertAdjacentHTML('beforeend', response.reviews.map(renderReviewCard).join(''));
  reviewsLoadMoreBtn.style.display = response.has_more ? 'inline-flex' : 'none';
  lucide.createIcons({ root: reviewsPageSection });
});

window.DB = {
  API_URL: '/api',

  setSession(username) {
    localStorage.setItem('techstore_session', username);
  },

  logout() {
    localStorage.removeItem('techstore_session');
  },

  getCurrentUser() {
    const username = localStorage.getItem('techstore_session');
    if (!username || username === 'null') return null;
    return { username };
  },

  async _fetch(endpoint, data, method = 'POST') {
    const options = {
      method: method,
      headers: { 'Content-Type': 'application/json' }
    };
    if (data) {
      options.body = JSON.stringify(data);
    }
    const res = await fetch(`${this.API_URL}${endpoint}`, options);
    const result = await res.json();
    if (!res.ok) {
      throw new Error(result.error || 'Server error');
    }
    return result;
  },

  async getProducts(params = null) {
    let endpoint = '/products';
    const effectiveParams = { limit: 2000, ...(params || {}) };
    if (effectiveParams) {
      const searchParams = new URLSearchParams();
      Object.entries(effectiveParams).forEach(([key, value]) => {
        if (value !== undefined && value !== null && `${value}` !== '') {
          searchParams.set(key, value);
        }
      });
      const query = searchParams.toString();
      if (query) endpoint += `?${query}`;
    }
    const res = await this._fetch(endpoint, null, 'GET');
    return res.products;
  },

  async getProductReviews(productId, params = null) {
    let endpoint = `/products/${productId}/reviews`;
    const searchParams = new URLSearchParams(params || {});
    const query = searchParams.toString();
    if (query) endpoint += `?${query}`;
    return await this._fetch(endpoint, null, 'GET');
  },

  async register(username, password) {
    const res = await this._fetch('/register', { username, password });
    this.setSession(res.username);
    return res;
  },

  async login(username, password) {
    const res = await this._fetch('/login', { username, password });
    this.setSession(res.username);
    return res;
  },

  async getProfile(username) {
    return await this._fetch(`/profile?${new URLSearchParams({ username }).toString()}`, null, 'GET');
  },

  async saveShippingAddress(username, shippingAddress) {
    return await this._fetch('/profile/address', { username, shipping_address: shippingAddress });
  },

  async bindCard(username, card, cvv, balance = null) {
    const payload = { username, card, cvv };
    if (balance !== null && balance !== undefined && `${balance}` !== '') {
      payload.balance = balance;
    }
    const res = await this._fetch('/bind_card', payload);
    return res;
  },

  async validateCheckout(username, card, cvv, shippingAddress = '', items = []) {
    return await this._fetch('/validate_checkout', {
      username,
      card,
      cvv,
      shipping_address: shippingAddress,
      items,
    });
  },

  async placeOrder(username, card, cvv, shippingAddress = '', items = []) {
    return await this._fetch('/purchase', {
      username,
      card,
      cvv,
      shipping_address: shippingAddress,
      items,
    });
  },

  async getOrders(username) {
    return await this._fetch(`/orders?${new URLSearchParams({ username }).toString()}`, null, 'GET');
  },

  async refundOrderItem(username, orderItemId, quantity = 1, reason = '') {
    return await this._fetch('/refund', {
      username,
      order_item_id: orderItemId,
      quantity,
      reason,
    });
  }
};

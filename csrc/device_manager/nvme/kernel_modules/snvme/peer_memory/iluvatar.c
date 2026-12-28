/*
 * iluvatar.c -- Iluvatar CoreX P2P backend for peer_memory.
 *
 * CoreX exports a small RDMA-style P2P API from itr_peer_mem_drv.ko
 * (non-GPL EXPORT_SYMBOL, so no license taint):
 *
 *   rdma_itr_p2p_get_pages(addr, size, &ctx)
 *   rdma_itr_p2p_put_pages(ctx)
 *   rdma_itr_p2p_dma_map_pages(struct device *dma_device,
 *                              struct sg_table *sg_head, void *ctx)
 *   rdma_itr_p2p_dma_unmap_pages(struct device *dma_device,
 *                                struct sg_table *sg_head, void *ctx)
 *
 * Semantics observed on ixdriver master (kmd/itr_peer_mem):
 *   - addr is a user-space GPU virtual address; the mem_handle is looked up
 *     by current->tgid, so the caller must be the process that allocated
 *     the GPU buffer (snvme's ioctl context satisfies this).
 *   - get_pages rounds the range to PAGE_SIZE (4 KiB on x86_64).
 *   - dma_map_pages allocates the sg_table itself (sg_alloc_table) and
 *     fills it with 2 GiB-granular bus-address chunks
 *     (PEER_MEM_SG_GRAIN_SIZE).  Callers that need per-GPU-page addresses
 *     (snvme uses 64 KiB pages) must expand the chunks themselves; that is
 *     what iluvatar_peer_dma_map_pages() below does.
 *   - dma_unmap_pages also frees the sg_table.
 *   - the free_callback argument of peer_memory_ops.get_pages has no
 *     counterpart in this API: CoreX cannot notify snvme when the GPU
 *     driver force-reclaims pages.  This is a known gap, logged once.
 *
 * Symbols are resolved at module load with __symbol_get(), so snvme.ko has
 * no link-time dependency on itr_peer_mem_drv.ko.
 *
 * Compile this backend with: make TUTTI_P2P_BACKEND=iluvatar
 *
 * SPDX-License-Identifier: GPL-2.0
 */
#define pr_fmt(fmt) "snvme: " fmt

#include <linux/module.h>
#include <linux/version.h>
#include <linux/mutex.h>
#include <linux/printk.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>

#include "peer_memory.h"

#define nvfs_err(FMT, ARGS...) pr_err("iluvatar-fs: " FMT, ## ARGS)
#define nvfs_dbg(FMT, ARGS...)                                  \
	do {                                                    \
		if (unlikely(nvfs_dbg_enabled))                 \
			pr_info("iluvatar-fs: " FMT, ## ARGS);  \
	} while (0)

int nvfs_dbg_enabled = 0;

struct peer_page_table {
	void     *ctx;      /* rdma_itr_p2p_get_pages context */
	uint64_t  vaddr;
	uint64_t  length;
	uint32_t  entries;  /* set by dma_map_pages: length / expect_page_size */
};

struct peer_dma_mapping {
	struct sg_table sgt;         /* owned by the CoreX peer-mem layer after map */
	uint64_t       *dma_addresses; /* per-GPU-page bus addresses (expanded) */
	uint32_t        entries;
};

typedef int  (*rdma_itr_p2p_get_pages_t)(unsigned long addr, size_t size,
					 void **ctx);
typedef void (*rdma_itr_p2p_put_pages_t)(void *ctx);
typedef int  (*rdma_itr_p2p_dma_map_pages_t)(struct device *dma_device,
					     void *sg_head, void *ctx);
typedef int  (*rdma_itr_p2p_dma_unmap_pages_t)(struct device *dma_device,
					       void *sg_head, void *ctx);

static rdma_itr_p2p_get_pages_t         itr_get_pages_p;
static rdma_itr_p2p_put_pages_t         itr_put_pages_p;
static rdma_itr_p2p_dma_map_pages_t     itr_dma_map_pages_p;
static rdma_itr_p2p_dma_unmap_pages_t   itr_dma_unmap_pages_p;

static bool iluvatar_no_free_cb_warned;

static inline void iluvatar_peer_put_symbols(void)
{
	if (itr_get_pages_p) {
		__symbol_put("rdma_itr_p2p_get_pages");
		itr_get_pages_p = NULL;
	}
	if (itr_put_pages_p) {
		__symbol_put("rdma_itr_p2p_put_pages");
		itr_put_pages_p = NULL;
	}
	if (itr_dma_map_pages_p) {
		__symbol_put("rdma_itr_p2p_dma_map_pages");
		itr_dma_map_pages_p = NULL;
	}
	if (itr_dma_unmap_pages_p) {
		__symbol_put("rdma_itr_p2p_dma_unmap_pages");
		itr_dma_unmap_pages_p = NULL;
	}
}

static int iluvatar_peer_init(void)
{
#ifdef HAVE_MODULE_MUTEX
	mutex_lock(&module_mutex);
#endif
	if (!itr_get_pages_p)
		itr_get_pages_p = __symbol_get("rdma_itr_p2p_get_pages");
	if (!itr_put_pages_p)
		itr_put_pages_p = __symbol_get("rdma_itr_p2p_put_pages");
	if (!itr_dma_map_pages_p)
		itr_dma_map_pages_p = __symbol_get("rdma_itr_p2p_dma_map_pages");
	if (!itr_dma_unmap_pages_p)
		itr_dma_unmap_pages_p = __symbol_get("rdma_itr_p2p_dma_unmap_pages");

	if (!itr_get_pages_p || !itr_put_pages_p ||
	    !itr_dma_map_pages_p || !itr_dma_unmap_pages_p) {
		nvfs_err("CoreX P2P symbols not found (is itr_peer_mem_drv loaded?)\n");
		goto error;
	}

#ifdef HAVE_MODULE_MUTEX
	mutex_unlock(&module_mutex);
#endif
	nvfs_dbg("CoreX P2P symbols resolved\n");
	return 0;

error:
#ifdef HAVE_MODULE_MUTEX
	mutex_unlock(&module_mutex);
#endif
	iluvatar_peer_put_symbols();
	return -1;
}

static void iluvatar_peer_exit(void)
{
#ifdef HAVE_MODULE_MUTEX
	mutex_lock(&module_mutex);
#endif
	iluvatar_peer_put_symbols();
#ifdef HAVE_MODULE_MUTEX
	mutex_unlock(&module_mutex);
#endif
}

static int iluvatar_peer_get_pages(uint64_t p2p_token, uint32_t va_space,
				   uint64_t vaddr, uint64_t length,
				   struct peer_page_table **pt,
				   void (*free_cb)(void *data), void *data)
{
	struct peer_page_table *npt;
	void *ctx = NULL;
	int ret;

	(void)p2p_token;
	(void)va_space;

	if (!pt)
		return -EINVAL;
	if (!itr_get_pages_p)
		return -ENOSYS;
	/* CoreX peer-mem rounds the range to 4 KiB; reject misaligned input
	 * instead of silently pinning a larger range than the caller asked. */
	if (!IS_ALIGNED(vaddr, PAGE_SIZE) || !IS_ALIGNED(length, PAGE_SIZE)) {
		nvfs_err("get_pages: unaligned range va=0x%llx len=0x%llx\n",
			 (unsigned long long)vaddr, (unsigned long long)length);
		return -EINVAL;
	}

	ret = itr_get_pages_p((unsigned long)vaddr, (size_t)length, &ctx);
	if (ret) {
		nvfs_dbg("rdma_itr_p2p_get_pages va=0x%llx len=0x%llx ret=%d\n",
			 (unsigned long long)vaddr, (unsigned long long)length, ret);
		return ret;
	}

	npt = kzalloc(sizeof(*npt), GFP_KERNEL);
	if (!npt) {
		itr_put_pages_p(ctx);
		return -ENOMEM;
	}
	npt->ctx = ctx;
	npt->vaddr = vaddr;
	npt->length = length;
	npt->entries = 0;

	if (free_cb && !iluvatar_no_free_cb_warned) {
		iluvatar_no_free_cb_warned = true;
		nvfs_err("CoreX P2P API cannot register a force-release callback; "
			 "snvme will not be notified if the GPU driver reclaims "
			 "pages (va=0x%llx)\n", (unsigned long long)vaddr);
	}

	*pt = npt;
	nvfs_dbg("get_pages va=0x%llx len=0x%llx ctx=%p\n",
		 (unsigned long long)vaddr, (unsigned long long)length, ctx);
	return 0;
}

static int iluvatar_peer_put_pages(uint64_t p2p_token, uint32_t va_space,
				   uint64_t vaddr, struct peer_page_table *pt)
{
	(void)p2p_token;
	(void)va_space;
	(void)vaddr;

	if (!pt)
		return -EINVAL;
	if (itr_put_pages_p && pt->ctx)
		itr_put_pages_p(pt->ctx);
	nvfs_dbg("put_pages ctx=%p\n", pt->ctx);
	kfree(pt);
	return 0;
}

static int iluvatar_peer_dma_map_pages(struct pci_dev *peer,
				       struct peer_page_table *pt,
				       struct peer_dma_mapping **dm,
				       uint32_t expect_page_size)
{
	struct peer_dma_mapping *ndm;
	struct scatterlist *sg;
	uint64_t total = 0;
	uint32_t pages, entry = 0;
	int i, ret;

	if (!peer || !pt || !pt->ctx || !dm || !expect_page_size)
		return -EINVAL;
	if (!itr_dma_map_pages_p)
		return -ENOSYS;

	ndm = kzalloc(sizeof(*ndm), GFP_KERNEL);
	if (!ndm)
		return -ENOMEM;

	/* The CoreX layer allocates and fills ndm->sgt (2 GiB chunks). */
	ret = itr_dma_map_pages_p(&peer->dev, &ndm->sgt, pt->ctx);
	if (ret) {
		nvfs_err("rdma_itr_p2p_dma_map_pages failed: %d\n", ret);
		kfree(ndm);
		return ret;
	}

	/* Count GPU pages before allocating the address array. */
	for_each_sg(ndm->sgt.sgl, sg, ndm->sgt.nents, i) {
		if (sg_dma_len(sg) % expect_page_size) {
			nvfs_err("dma_map: sg chunk len 0x%x is not a multiple of "
				 "page size 0x%x; refusing partial mapping\n",
				 sg_dma_len(sg), expect_page_size);
			ret = -EINVAL;
			goto unmap;
		}
		total += sg_dma_len(sg);
	}
	if (total != pt->length) {
		nvfs_err("dma_map: mapped 0x%llx bytes, expected 0x%llx\n",
			 (unsigned long long)total,
			 (unsigned long long)pt->length);
		ret = -EINVAL;
		goto unmap;
	}

	pages = (uint32_t)(total / expect_page_size);
	ndm->dma_addresses = kmalloc_array(pages, sizeof(uint64_t), GFP_KERNEL);
	if (!ndm->dma_addresses) {
		ret = -ENOMEM;
		goto unmap;
	}

	for_each_sg(ndm->sgt.sgl, sg, ndm->sgt.nents, i) {
		uint64_t addr = sg_dma_address(sg);
		uint32_t n = sg_dma_len(sg) / expect_page_size;
		uint32_t k;

		for (k = 0; k < n; k++)
			ndm->dma_addresses[entry++] = addr + (uint64_t)k * expect_page_size;
	}
	ndm->entries = entry;
	pt->entries = entry;

	nvfs_dbg("dma_map va=0x%llx pages=%u page_size=0x%x chunks=%d\n",
		 (unsigned long long)pt->vaddr, entry, expect_page_size,
		 ndm->sgt.nents);

	*dm = ndm;
	return 0;

unmap:
	itr_dma_unmap_pages_p(&peer->dev, &ndm->sgt, pt->ctx);
	kfree(ndm);
	return ret;
}

static int iluvatar_peer_dma_unmap_pages(struct pci_dev *peer,
					 struct peer_page_table *pt,
					 struct peer_dma_mapping *dm)
{
	if (!dm)
		return -EINVAL;
	if (peer && pt && pt->ctx && itr_dma_unmap_pages_p)
		itr_dma_unmap_pages_p(&peer->dev, &dm->sgt, pt->ctx);
	kfree(dm->dma_addresses);
	kfree(dm);
	return 0;
}

static int iluvatar_peer_free_dma_mapping(struct peer_dma_mapping *dm)
{
	if (!dm)
		return -EINVAL;
	kfree(dm->dma_addresses);
	kfree(dm);
	return 0;
}

static int iluvatar_peer_free_page_table(struct peer_page_table *pt)
{
	if (!pt)
		return -EINVAL;
	/* CoreX has no separate page-table object to free: the context is
	 * released by put_pages() and this path only runs after that. */
	kfree(pt);
	return 0;
}

static uint32_t iluvatar_pt_entries(const struct peer_page_table *pt)
{
	return pt ? pt->entries : 0;
}

static const uint64_t *iluvatar_dm_addresses(const struct peer_dma_mapping *dm)
{
	static const uint64_t fallback;

	if (!dm || !dm->dma_addresses)
		return &fallback;
	return dm->dma_addresses;
}

const struct peer_memory_ops peer_memory_ops = {
	.init              = iluvatar_peer_init,
	.exit              = iluvatar_peer_exit,
	.get_pages         = iluvatar_peer_get_pages,
	.put_pages         = iluvatar_peer_put_pages,
	.dma_map_pages     = iluvatar_peer_dma_map_pages,
	.dma_unmap_pages   = iluvatar_peer_dma_unmap_pages,
	.free_dma_mapping  = iluvatar_peer_free_dma_mapping,
	.free_page_table   = iluvatar_peer_free_page_table,
	.pt_entries        = iluvatar_pt_entries,
	.dm_addresses      = iluvatar_dm_addresses,
};

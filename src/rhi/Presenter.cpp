#include "hearth/rhi/Presenter.h"

namespace hearth::rhi {

	rg::RGTexture SwapchainGraph::Depth()
	{
		if (!m_DepthImported)
		{
			m_Depth = m_Presenter.ImportSwapchainDepth(m_Graph);
			m_DepthImported = true;
		}
		return m_Depth;
	}

	hearth::platform::Window* SwapchainGraph::Window() const
	{
		return m_Presenter.GetWindow();
	}

	uint32_t SwapchainGraph::Width() const
	{
		return m_Presenter.TargetWidth();
	}

	uint32_t SwapchainGraph::Height() const
	{
		return m_Presenter.TargetHeight();
	}

	Format SwapchainGraph::ColourFormat() const
	{
		return m_Presenter.TargetFormat();
	}

	Format SwapchainGraph::DepthFormat() const
	{
		return m_Presenter.DepthFormat();
	}

	void SwapchainGraph::BeginRendering(CommandList& list, bool clear) const
	{
		m_Presenter.BeginSwapchainRendering(list, m_ImageIndex, clear);
	}

} // namespace hearth::rhi
